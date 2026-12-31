/*
See the LICENSE file for licensing information.

Abstract:
Decides which video frames are worth reconstructing from. Drops frames that are
blurry compared with their neighbors, and collapses runs of frames where the
picture barely moves into the sharpest one.
*/

import Accelerate
import CoreGraphics
import Vision

enum FrameSelector {

    // MARK: - Tuning

    /// A frame is blurry when its sharpness is below this fraction of its neighbors' median.
    static let blurRatio = 0.35

    /// How many frames on each side count as neighbors for the blur check.
    static let blurNeighborCount = 5

    /// Frames are near-duplicates when the picture moved less than this fraction of the
    /// video's usual movement from one frame to the next.
    static let duplicateMotionRatio = 1.0 / 3

    /// Limits for the near-duplicate threshold, as fractions of the picture's width. The lower
    /// one is above the noise of a motionless shot, the upper one is about a swaying hand.
    static let duplicateMotionLimits = 0.001...0.01

    /// The share of pixels allowed to move further than the reported motion. Kept small so
    /// that an object turning in front of a still background still counts as movement.
    private static let motionPercentile = 0.95

    // MARK: - Selection

    struct Selection: Equatable {
        /// Indices of the frames to keep, in ascending order.
        var keptIndices: [Int] = []
        var blurryCount = 0
        var similarCount = 0
    }

    /// Choose the frames to keep.
    ///
    /// - Parameters:
    ///   - sharpness: The sharpness of each frame, in video order.
    ///   - motion: How far the picture moved between two frame indices, as a fraction of
    ///     its width. `nil` means unknown, which keeps the frame.
    static func select(
        sharpness: [Double],
        motion: (_ from: Int, _ to: Int) async throws -> Double?
    ) async rethrows -> Selection {
        let sharpIndices = sharpness.indices.filter { !isBlurry($0, in: sharpness) }

        var selection = Selection()
        selection.blurryCount = sharpness.count - sharpIndices.count
        guard let first = sharpIndices.first else { return selection }

        // How far the picture moved to reach each frame from the one before it.
        var steps: [Double?] = []
        for (previous, index) in zip(sharpIndices, sharpIndices.dropFirst()) {
            steps.append(try await motion(previous, index))
        }
        let duplicateMotion = duplicateMotionThreshold(for: steps.compactMap { $0 })

        // Measure motion from the first frame of each run, not the previous frame,
        // so that a slow pan adds up instead of collapsing into a single frame.
        var runStart = first
        selection.keptIndices = [first]
        for (position, index) in sharpIndices.enumerated().dropFirst() {
            let isSecondInRun = sharpIndices[position - 1] == runStart
            let moved = isSecondInRun ? steps[position - 1] : try await motion(runStart, index)

            if let moved, moved < duplicateMotion {
                selection.similarCount += 1
                let best = selection.keptIndices.count - 1
                if sharpness[index] > sharpness[selection.keptIndices[best]] {
                    selection.keptIndices[best] = index
                }
            } else {
                runStart = index
                selection.keptIndices.append(index)
            }
        }
        return selection
    }

    /// Sharpness depends on the subject as much as on focus, so compare a frame with its
    /// neighbors instead of a fixed threshold. A long blurry stretch lowers its own median
    /// and is kept, which avoids losing a whole side of the object.
    private static func isBlurry(_ index: Int, in sharpness: [Double]) -> Bool {
        let lower = max(0, index - blurNeighborCount)
        let upper = min(sharpness.count - 1, index + blurNeighborCount)
        let neighbors = sharpness[lower...upper].sorted()
        return sharpness[index] < neighbors[neighbors.count / 2] * blurRatio
    }

    /// Between two frames, a small object on a turntable can move less than the sway of a
    /// handheld camera that is standing still. No fixed threshold tells them apart, so use
    /// the pace of the video itself. The upper quartile ignores pauses in most of the video.
    private static func duplicateMotionThreshold(for steps: [Double]) -> Double {
        guard !steps.isEmpty else { return duplicateMotionLimits.lowerBound }
        let usualMotion = steps.sorted()[steps.count * 3 / 4]
        return min(
            max(usualMotion * duplicateMotionRatio, duplicateMotionLimits.lowerBound),
            duplicateMotionLimits.upperBound
        )
    }

    // MARK: - Measurements

    /// The variance of the image's Laplacian. Higher means more fine detail.
    static func sharpness(of image: CGImage) -> Double {
        let width = image.width, height = image.height
        guard width > 2, height > 2, let gray = grayscale(image, width: width, height: height),
              let data = gray.data else { return 0 }

        var pixels = [Float](repeating: 0, count: width * height)
        for row in 0..<height {
            let source = data.advanced(by: row * gray.bytesPerRow).assumingMemoryBound(to: UInt8.self)
            pixels.withUnsafeMutableBufferPointer { buffer in
                vDSP_vfltu8(source, 1, buffer.baseAddress! + row * width, 1, vDSP_Length(width))
            }
        }

        let laplacian: [Float] = [0, 1, 0, 1, -4, 1, 0, 1, 0]
        var edges = [Float](repeating: 0, count: pixels.count)
        vDSP_f3x3(pixels, vDSP_Length(height), vDSP_Length(width), laplacian, &edges)

        var mean: Float = 0, deviation: Float = 0
        vDSP_normalize(edges, 1, nil, 1, &mean, &deviation, vDSP_Length(edges.count))
        return Double(deviation * deviation)
    }

    /// How far the picture moved between two same-sized images, as a fraction of their width.
    /// Returns `nil` when it can't be measured.
    static func motion(from first: CGImage, to second: CGImage) -> Double? {
        let request = VNGenerateOpticalFlowRequest(targetedCGImage: second)
        request.computationAccuracy = .low
        request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
        do {
            try VNImageRequestHandler(cgImage: first).perform([request])
        } catch {
            return nil
        }
        guard let flow = request.results?.first?.pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(flow, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(flow, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(flow) else { return nil }

        let width = CVPixelBufferGetWidth(flow), height = CVPixelBufferGetHeight(flow)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(flow)
        guard width > 0, height > 0 else { return nil }

        var distances: [Float] = []
        distances.reserveCapacity(width * height)
        for row in 0..<height {
            let vectors = base.advanced(by: row * bytesPerRow).assumingMemoryBound(to: SIMD2<Float>.self)
            for column in 0..<width {
                let vector = vectors[column]
                distances.append((vector * vector).sum().squareRoot())
            }
        }
        vDSP.sort(&distances, sortOrder: .ascending)
        let index = Int(Double(distances.count - 1) * motionPercentile)
        return Double(distances[index]) / Double(width)
    }

    /// A small grayscale copy used to measure motion while keeping memory use low.
    static func thumbnail(of image: CGImage, maxDimension: Int = 320) -> CGImage? {
        let scale = min(1, Double(maxDimension) / Double(max(image.width, image.height)))
        let width = max(1, Int(Double(image.width) * scale))
        let height = max(1, Int(Double(image.height) * scale))
        return grayscale(image, width: width, height: height)?.makeImage()
    }

    private static func grayscale(_ image: CGImage, width: Int, height: Int) -> CGContext? {
        guard let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        context.interpolationQuality = .medium
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return context
    }
}
