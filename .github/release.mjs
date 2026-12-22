import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';

const pkg = JSON.parse(readFileSync('package.json', 'utf8'));
assert.equal(pkg.name, '@thefridaylabs/nanit');
const sha = process.env.GITHUB_SHA;
const git = (...args) => execFileSync('git', args, { encoding: 'utf8' }).trim();
assert.equal(git('rev-parse', 'HEAD'), sha);
const registry = await fetch('https://registry.npmjs.org/@thefridaylabs%2fnanit/latest', { cache: 'no-store' });
assert.ok(registry.ok, 'Cannot read npm latest');
const latest = await registry.json();
assert.match(latest.gitHead, /^[0-9a-f]{40}$/);
const files = ['src', 'docs', 'build.mjs', 'package-lock.json', 'README.md', 'LICENSE', 'package.json'];
if (git('rev-parse', 'origin/main') !== sha) {
  console.log('Skipped superseded commit');
} else if (!git('diff', '--name-only', latest.gitHead, sha, '--', ...files)) {
  console.log('SDK already published at ' + latest.version);
} else {
  git('merge-base', '--is-ancestor', latest.gitHead, sha);
  // Only bump the ephemeral checkout. GitHub never needs repository write access.
  const parts = version => {
    assert.match(version, /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/);
    return version.split('.').map(Number);
  };
  const current = parts(latest.version);
  const desired = parts(pkg.version);
  const change = desired.findIndex((value, i) => value !== current[i]);
  if (change === -1 || desired[change] < current[change]) {
    current[2]++;
    pkg.version = current.join('.');
    writeFileSync('package.json', JSON.stringify(pkg, null, 2) + '\n');
  }
  console.log('Publishing ' + pkg.version);
  appendFileSync(process.env.GITHUB_OUTPUT, 'version=' + pkg.version + '\n');
}
