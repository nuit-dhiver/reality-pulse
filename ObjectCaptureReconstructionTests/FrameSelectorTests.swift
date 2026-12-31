import XCTest
@testable import Object_Capture_Reconstruction
import AVFoundation
import CoreImage

final class FrameSelectorTests: XCTestCase {

    // MARK: - Selection

    /// Every frame counts as having moved.
    private let alwaysMoving: (Int, Int) -> Double? = { _, _ in 1 }

    func testIsolatedBlurryFrameIsDropped() async {
        var sharpness = [Double](repeating: 100, count: 20)
        sharpness[7] = 10

        let selection = await FrameSelector.select(sharpness: sharpness, motion: alwaysMoving)

        XCTAssertEqual(selection.keptIndices, Array(0..<20).filter { $0 != 7 })
        XCTAssertEqual(selection.blurryCount, 1)
        XCTAssertEqual(selection.similarCount, 0)
    }

    func testLongBlurryStretchKeepsItsCoverage() async {
        var sharpness = [Double](repeating: 100, count: 60)
        for index in 20..<40 { sharpness[index] = 10 }

        let selection = await FrameSelector.select(sharpness: sharpness, motion: alwaysMoving)

        // Only the edges, which still have mostly sharp neighbors, may go.
        XCTAssertTrue(Set(26..<34).isSubset(of: selection.keptIndices))
    }

    func testGraduallyPlainerSubjectIsNotMistakenForBlur() async {
        // From a detailed side of the object to a nearly plain one.
        let sharpness = (0..<40).map { 200 * pow(0.9, Double($0)) }

        let selection = await FrameSelector.select(sharpness: sharpness, motion: alwaysMoving)

        XCTAssertEqual(selection.blurryCount, 0)
        XCTAssertEqual(selection.keptIndices.count, 40)
    }

    func testStillRunCollapsesToItsSharpestFrame() async {
        let sharpness: [Double] = [100, 100, 90, 130, 95, 100, 100]
        // Frames 1...4 show the same picture.
        let position: [Double] = [0, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3]

        let selection = await FrameSelector.select(sharpness: sharpness) { abs(position[$1] - position[$0]) }

        XCTAssertEqual(selection.keptIndices, [0, 3, 5, 6])
        XCTAssertEqual(selection.similarCount, 3)
    }

    func testSlowPartOfAFastVideoIsNotCollapsedIntoOneFrame() async {
        // 30 fast steps of 5%, then 30 slow steps of 0.4%. The slow ones are each below
        // the threshold, but they add up.
        let steps = [Double](repeating: 0.05, count: 30) + [Double](repeating: 0.004, count: 30)
        let position = steps.reduce(into: [Double]()) { $0.append(($0.last ?? 0) + $1) }
        let sharpness = [Double](repeating: 100, count: 60)

        let selection = await FrameSelector.select(sharpness: sharpness) { position[$1] - position[$0] }

        XCTAssertEqual(Array(selection.keptIndices.prefix(30)), Array(0..<30))
        XCTAssertEqual(selection.keptIndices.count, 40)
    }

    func testSteadySlowMovementIsKept() async {
        // Like a small object on a turntable: less movement than a swaying hand, all useful.
        // It pauses for a third of the video.
        let steps = (0..<60).map { (20..<40).contains($0) ? 0 : 0.0038 }
        let position = steps.reduce(into: [Double]()) { $0.append(($0.last ?? 0) + $1) }
        let sharpness = [Double](repeating: 100, count: 60)

        let selection = await FrameSelector.select(sharpness: sharpness) { position[$1] - position[$0] }

        XCTAssertEqual(selection.keptIndices.count, 40)
        XCTAssertEqual(selection.similarCount, 20)
    }

    func testMotionlessVideoCollapsesToOneFrame() async {
        // Compression noise alone reads as a little movement.
        let selection = await FrameSelector.select(sharpness: [100, 101, 100, 99]) { _, _ in 0.0003 }
        XCTAssertEqual(selection.keptIndices, [1])
    }

    func testUnknownMotionKeepsFrames() async {
        let selection = await FrameSelector.select(sharpness: [100, 100, 100]) { _, _ in nil }
        XCTAssertEqual(selection.keptIndices, [0, 1, 2])
    }

    func testAlwaysKeepsAtLeastOneFrame() async {
        for sharpness in [[0], [0, 0, 0], [100, 1], [1, 100, 1]] as [[Double]] {
            let selection = await FrameSelector.select(sharpness: sharpness) { _, _ in 0 }
            XCTAssertFalse(selection.keptIndices.isEmpty, "\(sharpness)")
            XCTAssertEqual(
                selection.keptIndices.count + selection.blurryCount + selection.similarCount,
                sharpness.count
            )
        }
        let empty = await FrameSelector.select(sharpness: [], motion: alwaysMoving)
        XCTAssertEqual(empty, FrameSelector.Selection())
    }

    // MARK: - Measurements

    func testBlurLowersSharpness() throws {
        let scene = try Scene.image()
        let blurred = try Scene.image(blur: 6)
        XCTAssertLessThan(
            FrameSelector.sharpness(of: blurred),
            FrameSelector.sharpness(of: scene) * FrameSelector.blurRatio
        )
    }

    func testMotionOfIdenticalPicturesIsBelowThreshold() throws {
        let motion = try XCTUnwrap(motion(from: Scene.image(), to: Scene.image()))
        XCTAssertLessThan(motion, FrameSelector.duplicateMotionLimits.lowerBound)
    }

    func testMotionOfShiftedPictureIsAboveThreshold() throws {
        let motion = try XCTUnwrap(motion(from: Scene.image(), to: Scene.image(sceneOffset: 40)))
        XCTAssertGreaterThan(motion, FrameSelector.duplicateMotionLimits.upperBound)
    }

    func testObjectMovingOnStillBackgroundCountsAsMotion() throws {
        let motion = try XCTUnwrap(motion(from: Scene.image(), to: Scene.image(objectOffset: 40)))
        XCTAssertGreaterThan(motion, FrameSelector.duplicateMotionLimits.upperBound)
    }

    private func motion(from first: CGImage, to second: CGImage) throws -> Double? {
        FrameSelector.motion(
            from: try XCTUnwrap(FrameSelector.thumbnail(of: first)),
            to: try XCTUnwrap(FrameSelector.thumbnail(of: second))
        )
    }

    // MARK: - Extraction

    func testExtractionSkipsStillAndBlurryPartsOfAVideo() async throws {
        // 4 s moving, 4 s still, 4 s moving with a 1 s shake in the middle.
        let videoURL = try await Scene.writeVideo(seconds: 12) { time in
            let travel = time < 4 ? time : max(4, time - 4)
            let isShaking = (9.5..<10.5).contains(time)
            return try Scene.image(sceneOffset: travel * 60, blur: isShaking ? 12 : 0)
        }
        defer { try? FileManager.default.removeItem(at: videoURL) }

        let storage = VideoFrameStorage.temporary()
        defer { try? FileManager.default.removeItem(at: storage.directory) }
        let filtered = try await VideoHelper.extractFrames(from: videoURL, storage: storage) { _ in }
        let everything = try await VideoHelper.extractFrames(
            from: videoURL, skipBlurryAndSimilar: false, storage: storage
        ) { _ in }

        XCTAssertEqual(everything.frameCount, 24)
        XCTAssertEqual(everything.blurryCount + everything.similarCount, 0)
        XCTAssertEqual(ImageHelper.getListOfURLs(from: everything.outputDirectory).count, 24)

        XCTAssertEqual(filtered.blurryCount, 2)
        XCTAssertTrue((6...8).contains(filtered.similarCount), "\(filtered)")
        XCTAssertEqual(filtered.frameCount + filtered.blurryCount + filtered.similarCount, 24)
        XCTAssertEqual(ImageHelper.getListOfURLs(from: filtered.outputDirectory).count, filtered.frameCount)
    }

    func testCancelledExtractionThrows() async throws {
        let videoURL = try await Scene.writeVideo(seconds: 2) { try Scene.image(sceneOffset: $0 * 60) }
        defer { try? FileManager.default.removeItem(at: videoURL) }

        for skip in [true, false] {
            let task = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                return try await VideoHelper.extractFrames(
                    from: videoURL, skipBlurryAndSimilar: skip, storage: .temporary()
                ) { _ in }
            }
            do {
                _ = try await task.value
                XCTFail("Expected the extraction to throw")
            } catch {}
        }
    }
}

/// Draws a textured backdrop with a textured object in front of it.
private enum Scene {
    static let size = CGSize(width: 960, height: 540)
    private static let context = CIContext()

    static func image(sceneOffset: Double = 0, objectOffset: Double = 0, blur: Double = 0) throws -> CGImage {
        let bounds = CGRect(origin: .zero, size: size)
        let object = CGRect(x: 330 + sceneOffset + objectOffset, y: 120, width: 300, height: 300)
        var picture = texture(offset: sceneOffset + objectOffset + 5000)
            .cropped(to: object)
            .composited(over: texture(offset: sceneOffset))
        if blur > 0 {
            picture = picture.applyingGaussianBlur(sigma: blur)
        }
        return try XCTUnwrap(context.createCGImage(picture, from: bounds))
    }

    /// Speckles a few pixels wide, like a detailed surface.
    private static func texture(offset: Double) -> CIImage {
        CIFilter(name: "CIRandomGenerator")!.outputImage!
            .applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 0])
            .composited(over: CIImage(color: .gray))
            .transformed(by: CGAffineTransform(scaleX: 8, y: 8).concatenating(.init(translationX: offset - 1000, y: 0)))
    }

    static func writeVideo(seconds: Double, frame: (Double) throws -> CGImage) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: size.width,
            AVVideoHeightKey: size.height
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: size.width,
            kCVPixelBufferHeightKey as String: size.height
        ])
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)

        let framesPerSecond = 30
        for index in 0..<Int(seconds * Double(framesPerSecond)) {
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(5)) }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, try XCTUnwrap(adaptor.pixelBufferPool), &buffer)
            let pixelBuffer = try XCTUnwrap(buffer)
            context.render(CIImage(cgImage: try frame(Double(index) / Double(framesPerSecond))), to: pixelBuffer)
            adaptor.append(pixelBuffer, withPresentationTime: CMTime(value: CMTimeValue(index), timescale: CMTimeScale(framesPerSecond)))
        }
        input.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed)
        return url
    }
}
