/*
See the LICENSE file for licensing information.

Abstract:
Choose a video file and extract its frames for use as photogrammetry input.
Extracted JPEG frames are written to `VideoFrameStorage`, and their folder is then
set as the image folder on the job draft.
*/

import AVFoundation
import SwiftUI
import UniformTypeIdentifiers
import os

private let logger = Logger(subsystem: ObjectCaptureReconstructionApp.subsystem,
                            category: "VideoInputView")

struct VideoInputView: View {
    @Environment(JobDraft.self) private var draft: JobDraft
    @Environment(AppDataModel.self) private var appDataModel: AppDataModel

    @State private var showFileImporter = false
    @State private var thumbnail: CGImage?
    @State private var extractionProgress: Double = 0
    @State private var isExtracting = false
    @State private var extraction: VideoHelper.ExtractionResult?
    @State private var extractionTask: Task<Void, Never>?
    /// The URL whose security scope this view opened. Tracked here rather than read
    /// from `draft.videoFile`, which can be cleared (e.g. by an input-mode switch)
    /// before this view releases the scope.
    @State private var scopedURL: URL?

    var body: some View {
        @Bindable var draft = draft

        LabeledContent("Video File:") {
            VStack(spacing: 6) {
                HStack {
                    Text(statusTitle)
                        .foregroundStyle(.secondary)
                        .font(.caption)

                    Spacer()

                    if draft.videoFile != nil {
                        Button {
                            clearVideo()
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .frame(height: 15)
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                    }
                }
                .padding([.leading, .trailing], 6)
                .padding(.top, 3)
                .frame(height: 20)

                Divider()
                    .padding(.top, -4)
                    .padding(.horizontal, 6)

                HStack {
                    if isExtracting {
                        ProgressView(value: extractionProgress)
                            .progressViewStyle(.linear)
                            .padding(.horizontal, 8)
                    } else if let thumbnail {
                        Image(decorative: thumbnail, scale: 1.0)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 45, height: 45)
                            .clipped()
                            .cornerRadius(6)
                    } else {
                        Image(systemName: "video")
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 28)
                            .foregroundStyle(.tertiary)
                    }
                }
                .frame(height: 35)

                Button {
                    logger.log("Opening an interface for selecting the video file...")
                    showFileImporter.toggle()
                } label: {
                    HStack {
                        if let videoFile = draft.videoFile {
                            Image(nsImage: NSWorkspace.shared.icon(forFile: videoFile.path))
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                            Text(videoFile.lastPathComponent)
                        } else {
                            Text("Choose Video...")
                        }
                        Spacer()
                    }
                }
                .padding(6)
                .disabled(isExtracting)
                .fileImporter(
                    isPresented: $showFileImporter,
                    allowedContentTypes: [.movie, .video, .mpeg4Movie, .quickTimeMovie]
                ) { result in
                    switch result {
                    case .success(let url):
                        let gotAccess = url.startAccessingSecurityScopedResource()
                        selectVideo(url, releaseScopeOnClear: gotAccess)
                    case .failure(let error):
                        draft.alertMessage = "\(error)"
                        draft.hasError = true
                    }
                }
            }
            .background(Color.gray.opacity(0.1))
            .cornerRadius(10)
            .onAppear {
                // Restore the thumbnail when the view reappears after extraction has already
                // completed (e.g. the user scrolled away and back). Skip if extraction is
                // still running since `selectVideo` will set the thumbnail on completion.
                guard !isExtracting, thumbnail == nil, let videoFile = draft.videoFile else { return }
                Task { thumbnail = await VideoHelper.thumbnail(for: videoFile) }
            }
        }
        .frame(height: 130)
        .dropDestination(for: URL.self) { items, _ in
            guard let url = items.first, VideoHelper.isVideoFile(url) else {
                logger.info("Dragged item is not a supported video file.")
                return false
            }
            selectVideo(url, releaseScopeOnClear: false)
            return true
        }
        .onDisappear {
            extractionTask?.cancel()
            releaseSecurityScope()
            // Keeps the frames if the sheet closed because the job was added.
            removeExtractedFrames()
        }

        LabeledContent("Frames:") {
            Toggle("Skip blurry and duplicate frames", isOn: $draft.skipBlurryAndSimilarFrames)
        }
        .onChange(of: draft.skipBlurryAndSimilarFrames) {
            if let videoFile = draft.videoFile {
                startExtraction(from: videoFile)
            }
        }
    }

    // MARK: - Helpers

    private var statusTitle: String {
        if isExtracting {
            return "Extracting frames… \(Int(extractionProgress * 100))%"
        } else if let extraction {
            return Self.summary(of: extraction)
        } else {
            return "Drag in a video file"
        }
    }

    private static func summary(of extraction: VideoHelper.ExtractionResult) -> String {
        var skipped: [String] = []
        if extraction.blurryCount > 0 { skipped.append("\(extraction.blurryCount) blurry") }
        if extraction.similarCount > 0 { skipped.append("\(extraction.similarCount) similar") }

        let frames = "\(extraction.frameCount) frames"
        return skipped.isEmpty ? frames : "\(frames) · skipped \(skipped.joined(separator: ", "))"
    }

    private func selectVideo(_ url: URL, releaseScopeOnClear: Bool) {
        releaseSecurityScope()
        scopedURL = releaseScopeOnClear ? url : nil
        draft.videoFile = url
        thumbnail = nil
        startExtraction(from: url)
    }

    private func startExtraction(from url: URL) {
        discardExtraction()
        isExtracting = true

        let skipBlurryAndSimilar = draft.skipBlurryAndSimilarFrames
        extractionTask = Task {
            do {
                let result = try await VideoHelper.extractFrames(
                    from: url,
                    framesPerSecond: 2.0,
                    skipBlurryAndSimilar: skipBlurryAndSimilar
                ) { @MainActor progress in
                    if !Task.isCancelled { self.extractionProgress = progress }
                }

                if Task.isCancelled {
                    appDataModel.scheduler.removeVideoFramesIfUnused(in: result.outputDirectory)
                    return
                }

                if result.frameCount == 0 {
                    draft.alertMessage = "No frames could be extracted from the selected video."
                    draft.hasError = true
                    draft.videoFile = nil
                } else {
                    draft.imageFolder = result.outputDirectory
                    extraction = result
                    let firstFrame = await VideoHelper.thumbnail(for: url)
                    if Task.isCancelled { return }
                    thumbnail = firstFrame
                }
            } catch {
                if Task.isCancelled { return }
                logger.warning("Frame extraction failed: \(error)")
                draft.alertMessage = error.localizedDescription
                draft.hasError = true
                draft.videoFile = nil
            }

            isExtracting = false
        }
    }

    private func clearVideo() {
        discardExtraction()
        releaseSecurityScope()
        draft.videoFile = nil
        thumbnail = nil
        isExtracting = false
    }

    /// Stops any extraction in progress and deletes the frames of the previous one.
    private func discardExtraction() {
        extractionTask?.cancel()
        removeExtractedFrames()
        extractionProgress = 0
        draft.imageFolder = nil
        draft.boundingBoxAvailable = false
    }

    private func removeExtractedFrames() {
        if let extraction {
            appDataModel.scheduler.removeVideoFramesIfUnused(in: extraction.outputDirectory)
        }
        extraction = nil
    }

    private func releaseSecurityScope() {
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = nil
    }
}
