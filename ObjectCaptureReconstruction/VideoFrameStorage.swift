/*
See the LICENSE file for licensing information.

Abstract:
Keeps the frames extracted from videos until no job needs them. They live in
Application Support because macOS may empty the temporary directory while a job
is still waiting in the queue.
*/

import Foundation
import os

private let logger = Logger(subsystem: ObjectCaptureReconstructionApp.subsystem,
                            category: "VideoFrameStorage")

struct VideoFrameStorage {
    static let standard = VideoFrameStorage(
        directory: URL.applicationSupportDirectory
            .appending(path: "ObjectCaptureReconstruction/VideoFrames", directoryHint: .isDirectory)
    )

    /// Holds one folder for each extracted video.
    let directory: URL

    /// Creates an empty folder for the frames of one video.
    func makeFolder() throws -> URL {
        let folder = directory
            .appending(path: "reality-pulse-frames-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    /// Deletes a folder made by `makeFolder()`. Leaves any other folder alone, because a job's
    /// image folder usually belongs to the user.
    func removeFolder(_ folder: URL) {
        guard contains(folder), FileManager.default.fileExists(atPath: folder.path) else { return }
        do {
            try FileManager.default.removeItem(at: folder)
            logger.log("Removed video frames: \(folder.lastPathComponent)")
        } catch {
            logger.warning("Could not remove video frames: \(error)")
        }
    }

    /// Deletes every folder that isn't in `usedFolders`.
    func removeFolders(except usedFolders: [URL]) {
        let usedNames = Set(usedFolders.filter(contains).map(\.lastPathComponent))
        let folders = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        )) ?? []
        for folder in folders where !usedNames.contains(folder.lastPathComponent) {
            removeFolder(folder)
        }
    }

    private func contains(_ folder: URL) -> Bool {
        folder.deletingLastPathComponent().resolvingSymlinksInPath().path
            == directory.resolvingSymlinksInPath().path
    }
}
