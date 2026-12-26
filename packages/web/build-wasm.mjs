// Build the same SIMD binary for the source checkout, npm and JSR. Rust
// panic locations may otherwise include the local compiler installation.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const options = new Map([['--adaptive', 'adaptive-lattice'], ['--rail-observation', 'rail-observation']]);
if (new Set(args).size !== args.length || args.some(arg => !options.has(arg))) {
  throw new Error('Usage: node packages/web/build-wasm.mjs [--adaptive] [--rail-observation]');
}
const root = fileURLToPath(new URL('../../', import.meta.url));
const sysroot = execFileSync('rustc', ['--print', 'sysroot'], { cwd: root, encoding: 'utf8' }).trim();
const target = resolve(root, process.env.CARGO_TARGET_DIR || 'target');
const flags = [
  '-Ctarget-feature=+simd128',
  `--remap-path-prefix=${resolve(root)}=/qristal`,
  `--remap-path-prefix=${sysroot}=/rust`,
];
execFileSync('cargo', [
  'build', '--locked', '--profile', 'wasm-release', '--target', 'wasm32-unknown-unknown',
  '-p', 'qristal-wasm', ...(args.length ? ['--features', args.map(arg => options.get(arg)).join(',')] : []),
], {
  cwd: root, stdio: 'inherit',
  env: { ...process.env, CARGO_TARGET_DIR: target, CARGO_ENCODED_RUSTFLAGS: flags.join('\x1f') },
});
const binary = readFileSync(resolve(target, 'wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm'));
for (const path of [resolve(root), sysroot]) {
  if (binary.includes(path)) throw new Error('Local build path in the Wasm artifact');
}
// Keep experimental bytes out of both publication packages.
const out = resolve(root, args.includes('--rail-observation')
  ? 'bench/target/rail-observation.wasm' : 'packages/web/wasm/qristal_wasm.wasm');
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, binary);
