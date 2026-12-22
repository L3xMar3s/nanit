import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createLoader } from '@thefridaylabs/nanit';
import { NanoWorkerClient, createPrefetchWorker } from '@thefridaylabs/nanit/client';

test('npm entry points resolve both workers without public assets', async () => {
  const loader = createLoader();
  loader.dispose();
  const client = new NanoWorkerClient();
  const worker = await readFile(client.url, 'utf8');
  client.dispose();
  assert.match(worker, /Nanit SDK License 1.0/);
  assert.match(worker, /nano-stream\.wgsl/);
  assert.match(worker, /@compute/);
  assert.doesNotMatch(worker, /import\.meta\.url|import\(["']\.\//);
  assert.equal(typeof createPrefetchWorker, 'function');
  assert.match(await readFile(new URL('../dist/prefetch.worker.js', import.meta.url), 'utf8'), /onmessage/);
});
