/*
See the LICENSE file for licensing information.

Abstract:
Helper class for extracting frames from a video file using AVFoundation.
RealityKit's PhotogrammetrySession requires a folder of still images as input,
so this helper converts video files into per-frame JPEG images saved in a
folder that is then used as the image folder for reconstruction.
*/

import AVFoundation
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers
import os

private let logger = Logger(subsystem: ObjectCaptureReconstructionApp.subsystem,
                            category: "VideoHelper")

class VideoHelper {
    /// Supported video file extensions.
    static let validVideoSuffixes: Set<String> = ["mp4", "mov", "m4v"]

    enum ExtractionError: Error, LocalizedError {
        case invalidVideoFile
        case noVideoTrack
        case cannotCreateOutputDirectory

        var errorDescription: String? {
            switch self {
            case .invalidVideoFile:
                return "The selected file is not a valid video or its duration could not be read."
            case .noVideoTrack:
                return "No video track found in the selected file."
            case .cannotCreateOutputDirectory:
                return "Cannot create a folder for the extracted frames."
            }
        }
    }

    struct ExtractionResult {
        let outputDirectory: URL
        /// The number of frames written to `outputDirectory`.
        let frameCount: Int
        /// Frames left out because they were blurry.
        var blurryCount = 0
        /// Frames left out because the picture had barely moved.
        var similarCount = 0
    }

    /// How many frames to compare when picking the sharpest one for each saved frame.
    private static let candidatesPerFrame = 4

    /// How much sharper a later candidate must be to replace an earlier one. Without this,
    /// tiny differences between equally sharp frames would space the saved frames unevenly.
    private static let minimumSharpnessGain = 1.1

    /// The longest side of the images used to judge frames. Large enough to show motion blur.
    private static let analysisDimension = 1024.0

    /// The share of the progress bar given to judging frames before writing them.
    private static let analysisProgressShare = 0.6

    /// Extracts frames from a video file and saves them as JPEG images.
    ///
    /// - Parameters:
    ///   - videoURL: The URL of the video file to process.
    ///   - framesPerSecond: How many frames to capture per second of video (default: 2).
    ///     Values below 0.5 are clamped to 0.5 (one frame every two seconds).
    ///   - skipBlurryAndSimilar: Whether to pick the sharpest frame of each moment, and leave
    ///     out blurry frames and frames that show nearly the same picture (default: true).
    ///   - storage: Where to create the output directory.
    ///   - progressHandler: Called on the main actor with a value in 0.0–1.0 as frames are processed.
    /// - Returns: The output directory and how many frames were written and skipped.
    static func extractFrames(
        from videoURL: URL,
        framesPerSecond: Double = 2.0,
        skipBlurryAndSimilar: Bool = true,
        storage: VideoFrameStorage = .standard,
        progressHandler: @escaping @MainActor (Double) -> Void
    ) async throws -> ExtractionResult {
        let asset = AVURLAsset(url: videoURL)

        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard !tracks.isEmpty else {
            throw ExtractionError.noVideoTrack
        }

        let duration = try await asset.load(.duration)
        let durationSeconds = CMTimeGetSeconds(duration)
        guard durationSeconds > 0 else {
            throw ExtractionError.invalidVideoFile
        }

        // Build the list of sample times at the requested cadence.
        let clampedFPS = max(framesPerSecond, 0.5)
        if clampedFPS != framesPerSecond {
            logger.warning("framesPerSecond (\(framesPerSecond)) is below minimum; clamped to \(clampedFPS).")
        }
        let frameInterval = 1.0 / clampedFPS
        var times: [CMTime] = []
        var t = 0.0
        while t < durationSeconds {
            times.append(CMTime(seconds: t, preferredTimescale: 600))
            t += frameInterval
        }

        guard skipBlurryAndSimilar else {
            let tolerance = CMTime(seconds: frameInterval / 2.0, preferredTimescale: 600)
            return try await writeFrames(
                at: times, of: asset, tolerance: tolerance, storage: storage, progressHandler: progressHandler
            )
        }

        let (selectedTimes, selection) = try await selectFrames(
            at: times, of: asset, frameInterval: frameInterval, durationSeconds: durationSeconds
        ) { progressHandler($0 * analysisProgressShare) }

        // Ask for the exact frames that were judged, not their neighbors.
        var result = try await writeFrames(at: selectedTimes, of: asset, tolerance: .zero, storage: storage) {
            progressHandler(analysisProgressShare + $0 * (1 - analysisProgressShare))
        }
        result.blurryCount = selection.blurryCount
        result.similarCount = selection.similarCount
        logger.log("Skipped \(selection.blurryCount) blurry and \(selection.similarCount) similar frames.")
        return result
    }

    /// Judges small versions of the frames and returns the times of the ones worth saving.
    private static func selectFrames(
        at times: [CMTime],
        of asset: AVAsset,
        frameInterval: Double,
        durationSeconds: Double,
        progressHandler: @escaping @MainActor (Double) -> Void
    ) async throws -> (times: [CMTime], selection: FrameSelector.Selection) {
        let candidateInterval = frameInterval / Double(candidatesPerFrame)
        var frameIndices: [CMTime: Int] = [:]
        var candidateTimes: [CMTime] = []
        for (index, time) in times.enumerated() {
            for candidate in 0..<candidatesPerFrame {
                let offset = CMTime(seconds: Double(candidate) * candidateInterval, preferredTimescale: 600)
                guard CMTimeGetSeconds(time + offset) < durationSeconds else { break }
                frameIndices[time + offset] = index
                candidateTimes.append(time + offset)
            }
        }

        let tolerance = CMTime(seconds: candidateInterval / 2.0, preferredTimescale: 600)
        let generator = makeGenerator(for: asset, tolerance: tolerance)
        generator.maximumSize = CGSize(width: analysisDimension, height: analysisDimension)
        defer { generator.cancelAllCGImageGeneration() }

        // Read the candidates as one batch, which is several times faster than one by one.
        var best = [(time: CMTime, sharpness: Double, thumbnail: CGImage)?](repeating: nil, count: times.count)
        var processedCount = 0
        for await result in generator.images(for: candidateTimes) {
            try Task.checkCancellation()
            processedCount += 1
            switch result {
            case .success(let requestedTime, let image, let actualTime):
                guard let index = frameIndices[requestedTime] else { continue }
                // Take the first frame of this moment, unless a later one is clearly sharper.
                let sharpness = FrameSelector.sharpness(of: image)
                let isBetter = best[index].map { sharpness > $0.sharpness * minimumSharpnessGain } ?? true
                if isBetter, let thumbnail = FrameSelector.thumbnail(of: image) {
                    best[index] = (actualTime, sharpness, thumbnail)
                }
            case .failure(let requestedTime, let error):
                logger.warning("Frame analysis failed at \(CMTimeGetSeconds(requestedTime), format: .fixed(precision: 2))s: \(error)")
            }
            await progressHandler(0.5 * Double(processedCount) / Double(candidateTimes.count))
        }
        try Task.checkCancellation()

        let frames = best.compactMap { $0 }
        var comparisonCount = 0
        let selection = try await FrameSelector.select(sharpness: frames.map(\.sharpness)) { from, to in
            try Task.checkCancellation()
            comparisonCount += 1
            // Long pauses need a few more comparisons than there are frames.
            await progressHandler(0.5 + 0.5 * min(1, Double(comparisonCount) / Double(frames.count)))
            return autoreleasepool {
                FrameSelector.motion(from: frames[from].thumbnail, to: frames[to].thumbnail)
            }
        }
        return (selection.keptIndices.map { frames[$0].time }, selection)
    }

    /// Saves the frames at the given times as full-size JPEG images in a new folder.
    private static func writeFrames(
        at times: [CMTime],
        of asset: AVAsset,
        tolerance: CMTime,
        storage: VideoFrameStorage,
        progressHandler: @escaping @MainActor (Double) -> Void
    ) async throws -> ExtractionResult {
        let outputDirectory: URL
        do {
            outputDirectory = try storage.makeFolder()
        } catch {
            throw ExtractionError.cannotCreateOutputDirectory
        }

        let generator = makeGenerator(for: asset, tolerance: tolerance)
        var frameCount = 0

        for (index, time) in times.enumerated() {
            if Task.isCancelled {
                storage.removeFolder(outputDirectory)
                throw CancellationError()
            }

            let cgImage: CGImage
            do {
                (cgImage, _) = try await generator.image(at: time)
            } catch {
                logger.warning("Frame extraction failed at \(CMTimeGetSeconds(time), format: .fixed(precision: 2))s: \(error)")
                continue
            }

            let frameFilename = String(format: "frame_%06d.jpg", index)
            let frameURL = outputDirectory.appending(path: frameFilename)

            if let destination = CGImageDestinationCreateWithURL(
                frameURL as CFURL, UTType.jpeg.identifier as CFString, 1, nil
            ) {
                let properties = [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary
                CGImageDestinationAddImage(destination, cgImage, properties)
                if CGImageDestinationFinalize(destination) {
                    frameCount += 1
                }
            }

            await progressHandler(Double(index + 1) / Double(times.count))
        }
        logger.log("Extracted \(frameCount) of \(times.count) frames")
        return ExtractionResult(outputDirectory: outputDirectory, frameCount: frameCount)
    }

    private static func makeGenerator(for asset: AVAsset, tolerance: CMTime) -> AVAssetImageGenerator {
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        return generator
    }

    /// Returns `true` when the URL's file extension matches a supported video format.
    static func isVideoFile(_ url: URL) -> Bool {
        guard url.isFileURL else { return false }
        return validVideoSuffixes.contains(url.pathExtension.lowercased())
    }

    /// Generates a thumbnail from the first frame of the video at the given URL.
    static func thumbnail(for videoURL: URL) async -> CGImage? {
        let asset = AVURLAsset(url: videoURL)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        return try? await generator.image(at: .zero).image
    }
}
