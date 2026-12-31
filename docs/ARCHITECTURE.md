# Reality Pulse Architecture

Reality Pulse is a native macOS SwiftUI app built around Apple Object Capture's `PhotogrammetrySession`. The app's main responsibility is to turn single-session reconstruction into a persistent, scheduled, retryable queue.

## Runtime Flow

```text
ObjectCaptureReconstructionApp
  -> ContentView
    -> AppDataModel
      -> JobScheduler
        -> PhotogrammetrySession
      -> JobStore
        -> SwiftData
```

1. `ObjectCaptureReconstructionApp` creates the SwiftData model container.
2. `ContentView` creates `AppDataModel`, runs launch recovery, and loads persisted jobs.
3. The queue UI edits `ReconstructionJob` values through `JobScheduler`.
4. `JobScheduler` selects the next pending job, resolves folder bookmarks, and creates a `PhotogrammetrySession`.
5. Session outputs update progress, completion metadata, job status, and user notifications.
6. `JobStore` persists every meaningful queue and schedule mutation through SwiftData.

## Main Components

### App Entry

`ObjectCaptureReconstructionApp` owns the app-level SwiftData container and creates a single `Reality Pulse` window.

### App State

`AppDataModel` holds shared UI state:

- the `JobScheduler`
- job setup sheet state
- schedule sheet state
- editing state
- persistence alert state

SwiftUI views receive it through `@Environment(AppDataModel.self)`.

### Queue And Scheduler

`JobScheduler` owns the in-memory job array and scheduler state. It handles:

- add, remove, edit, retry, and reorder operations
- pending-job selection
- delay and allowed-hours scheduling
- pause-between-jobs behavior
- cancellation
- sleep prevention
- notification dispatch
- per-output retry preparation

The scheduler does not auto-start restored work after launch. The user must press **Start**.

### Persistence

`JobStore` is the persistence boundary used by the scheduler. It stores:

- `PersistentJob`
- `PersistentScheduleSettings`
- `PersistentMigrationState`

`ReconstructionJob` remains the app-facing model. `PersistentJob` maps it to SwiftData fields, including encoded folders, bookmarks, Object Capture settings, queue order, status, progress, errors, timestamps, and completed output filenames.

Launch recovery:

- migrates legacy JSON files once if present
- marks previously running jobs as `interrupted`
- preserves completed, failed, cancelled, interrupted, and pending history

### Reconstruction Jobs

`ReconstructionJob` describes one input image folder and one output model name. A job can request multiple detail levels. Each level produces one `PhotogrammetrySession.Request.modelFile` and one USDZ file:

```text
<model-name>-<detail-level>.usdz
```

Completed output filenames are recorded when `PhotogrammetrySession.Output.requestComplete` is received.

### Video Input

`PhotogrammetrySession` needs still images, so `VideoHelper.extractFrames` turns a video into a folder of JPEGs (2 per second) that becomes the job's image folder. By default it also leaves out frames that slow reconstruction down or hurt matching:

1. For every half second, compare four small frames and take the first one, unless a later one is clearly sharper.
2. `FrameSelector` drops frames that are blurry compared with their neighbors. The check is relative because a plain object has little detail even in focus. A long blurry stretch is kept, so that no side of the object goes missing.
3. `FrameSelector` measures how far the picture moved with Vision optical flow, and collapses runs that barely moved into their sharpest frame. "Barely" is relative to the pace of the video, because an object on a turntable can move less than the sway of a handheld camera that is standing still.
4. Only the selected frames are decoded at full size and saved.

The **Skip blurry and duplicate frames** checkbox in the job setup sheet turns this off, which saves one frame every half second as is. The tuning values are constants at the top of `FrameSelector`.

`VideoFrameStorage` keeps the frames in `Application Support/ObjectCaptureReconstruction/VideoFrames`, because macOS may empty the temporary directory while a job is still queued. Nothing else cleans that folder, so the app deletes frames when:

- the setup sheet closes, or switches to another input, without the frames being used by a job
- their job completes, is removed, or gets another input
- the app launches and no unfinished job uses them. This is skipped if the queue could not be loaded or another copy of the app is running.

Failed, cancelled, and interrupted jobs keep their frames until they are removed.

### Additional Exports

After a job completes, `ModelExportService` converts each completed USDZ into the job's selected `ModelExportFormat`s, written next to it:

- `gltf` / `glb`: `USDZToGLTFConverter` (Model I/O import, custom glTF serializer).
- `gaussianSplat`: `SplatSampleGenerator` samples the surface into a 3DGS `.ply`.
- `textSculpture`: `TextSculptureGenerator` rebuilds the model out of letters as `<model-name>-<detail-level>-text.glb`. Text is shaped with Core Text (`GlyphShaper`) and placed either along horizontal contour rings (`ContourSlicer`) or on sampled surface points, rasterized into one alpha-cut atlas (`GlyphAtlas`), and colored per letter from the base-color texture or a single ink. Per-job settings live in `TextSculptureOptions`.

### Conversion Jobs

A job with `inputKind == .usdzModel` converts an existing USDZ file instead of reconstructing. The source file URL and bookmark are stored in the same input slot as an image folder (`imageFolder` / `imageFolderBookmark`). The scheduler skips `PhotogrammetrySession` and runs `ModelExportService.export` once per selected format, writing:

```text
<model-name>[-text].<gltf|glb|ply>
```

Retrying a conversion job re-runs every format and overwrites existing files.

### Interrupted Retry Handling

Retry handling is deliberately conservative:

- if an output was recorded complete and the USDZ still exists, skip it
- if a destination USDZ exists without a recorded completion, delete it before retry
- if every requested output is already complete, mark the job complete without starting a new session

This avoids `file already exists` failures while preventing partial or ambiguous files from being treated as finished models.

### Settings UI

The `Settings/` views configure `PhotogrammetrySession.Configuration`, including:

- detail level
- additional model outputs
- mesh primitive
- masking
- bounding-box behavior
- custom polygon count
- texture maps
- texture format
- texture dimension

### Processing UI

The `Processing/` views display progress, estimated time remaining, completion state, and USDZ preview with RealityKit.

## Data And File Access

The app is sandboxed. User-selected input and output folders are stored with security-scoped bookmarks so the queue can access them after relaunch.

## Test Coverage

The focused test target verifies:

- stable queue ordering
- status history persistence
- schedule persistence
- completed output metadata persistence
- launch recovery from running to interrupted
- interrupted retry reset behavior
- completed-output preservation on retry
- stale output deletion before retry
- one-time legacy JSON migration
- video frame selection (blurry, still, and slowly moving footage) and extraction
- video frame storage and cleanup
