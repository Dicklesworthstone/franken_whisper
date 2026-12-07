import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate as tick } from "node:timers/promises";
import { MicrophoneDraft } from "../live-draft.js";

function fixture() {
  let resolve, reject;
  const ranges = [], rows = [], errors = [];
  const recorder = { frames: 0, sampleRate: 10, wavBetween(start, end) {
    ranges.push([start, end]);
    return new Blob([new Uint8Array(end - start)]);
  }};
  const draft = new MicrophoneDraft(recorder, () => new Promise((yes, no) => {
    resolve = yes; reject = no;
  }), segments => rows.push(...segments), error => errors.push(error));
  return { draft, recorder, ranges, rows, errors, resolve: r => resolve(r), reject: e => reject(e) };
}

test("the live draft cuts at a pause and serializes backlogged audio in source time", async () => {
  const f = fixture();
  f.recorder.frames = 20; f.draft.observe(0.3);
  assert.deepEqual(f.ranges, []);
  f.recorder.frames = 42; f.draft.observe(0.002);
  await tick();
  assert.deepEqual(f.ranges, [[0,42]]);
  f.recorder.frames = 261;
  for (let i = 0; i < 100; i++) f.draft.observe(0.2);
  assert.equal(f.ranges.length, 1);
  f.resolve({segments:[{start_sec:0.5,end_sec:10,text:"First"}]});
  await tick();
  assert.deepEqual(f.ranges, [[0,42],[42,122]]);
  f.resolve({segments:[
    {start_sec:1,end_sec:2,text:"Second"}, {start_sec:9,end_sec:10,text:"Outside"},
  ]});
  await tick();
  assert.deepEqual(f.rows, [
    {start_sec:0.5,end_sec:4.2,text:"First"}, {start_sec:5.2,end_sec:6.2,text:"Second"},
  ]);
  assert.deepEqual(f.ranges.at(-1), [122,202]);
  f.draft.close();
  f.resolve({segments:[{start_sec:0,end_sec:8,text:"Late"}]});
  await tick();
  assert.equal(f.rows.length, 2);
  assert.equal(f.ranges.length, 3);
});

test("finishing before a slice reaches the worker suppresses preview submission", async () => {
  const f = fixture(); let dispatches = 0;
  f.draft.decode = () => { dispatches++; return Promise.resolve({segments:[]}); };
  f.recorder.frames = 80; f.draft.observe(0);
  f.draft.close();
  await tick();
  assert.equal(dispatches, 0);
  assert.deepEqual(f.rows, []);
});

test("a failed draft decode stops preview work without cancelling the recorder", async () => {
  const f = fixture();
  f.recorder.frames = 160; f.draft.observe(0.4);
  await tick(); f.reject(new Error("decoder stopped")); await tick();
  assert.equal(f.errors.length, 1);
  f.recorder.frames = 260; f.draft.observe(0.4); await tick();
  assert.deepEqual(f.ranges, [[0,80]]);
  assert.equal(f.recorder.frames, 260);
});
