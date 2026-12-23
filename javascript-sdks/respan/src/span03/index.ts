/** respan: build real-time video applications and agents on Span-03. */

export { VERSION } from "./version.js";
export type { Where } from "./coordinates.js";
export { imageBytes, sniffImageType, type FrameData, type ImageType } from "./image.js";
export { observation, type Observation } from "./observations.js";
export * from "./signals/index.js";
export { Timeline, type Segment } from "./timeline.js";
export {
  CountChanged,
  EventFired,
  StateStarted,
  StateEnded,
  SignalEvent,
  type Verification,
} from "./events.js";
export { SpanError } from "./error.js";
export { Question, type QuestionKind, type QuestionInput, type Questions } from "./questions.js";
export {
  type Answer,
  type AnswerValue,
  type FrameResult,
  type StreamConfig,
  type CreateStreamResponse,
  type FilterOptions,
  type StreamState,
} from "./protocol.js";
export { Span, type SpanOptions, type ConnectOptions } from "./api.js";
export { FilterEngine } from "./filters.js";
export { Stream } from "./stream.js";
export { WebCodecsVp9Encoder } from "./webcodecs.js";
export type { WatchOptions, WatchSource } from "./watch.js";
