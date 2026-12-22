import { build } from 'esbuild';
import { readFile, readdir, mkdir, writeFile } from 'node:fs/promises';

// One same-origin module worker preserves SharedWorker identity across tabs.
// The development sources can still be served as individual modules.
await mkdir('dist', { recursive: true });
const license = await readFile('LICENSE', 'utf8');
const common = {
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  banner: { js: '/*!\n' + license + '*/' }
};
const shaders = {};
for (const name of (await readdir('src')).sort()) {
  if (name.endsWith('.wgsl')) shaders['./' + name] = await readFile('src/' + name, 'utf8');
}
const worker = await build({
  ...common, entryPoints: ['src/nano.worker.js'], outfile: 'dist/nano.worker.js',
  write: false, plugins: [{
    name: 'nanit-shaders',
    setup(builder) {
      builder.onLoad({filter: /nano-shaders\.js$/}, () => ({
        contents: `const shaders = ${JSON.stringify(shaders)};
          export function fetchShader(name) {
            if (!Object.hasOwn(shaders, name)) throw Error('Missing shader ' + name);
            return new Response(shaders[name]);
          }`
      }));
    }
  }]
});
const code = worker.outputFiles[0].text;
if (code.includes('import.meta.url') || /import\(["']\.\//.test(code)) throw Error('Unbundled worker asset');
await writeFile('dist/nano.worker.js', code);
await build({
  ...common, outdir: 'dist',
  entryPoints: ['src/index.js', 'src/nano-worker-client.js', 'src/prefetch.worker.js']
});
