// Build the same SIMD binary for the source checkout, npm and JSR. Rust
// panic locations may otherwise include the local compiler installation.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
if (args.length > 1 || (args.length && args[0] !== '--adaptive')) {
  throw new Error('Usage: node packages/web/build-wasm.mjs [--adaptive]');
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
  '-p', 'qristal-wasm', ...(args.length ? ['--features', 'adaptive-lattice'] : []),
], {
  cwd: root, stdio: 'inherit',
  env: { ...process.env, CARGO_TARGET_DIR: target, CARGO_ENCODED_RUSTFLAGS: flags.join('\x1f') },
});
const binary = readFileSync(resolve(target, 'wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm'));
for (const path of [resolve(root), sysroot]) {
  if (binary.includes(path)) throw new Error('Local build path in the Wasm artifact');
}
const out = resolve(root, 'packages/web/wasm/qristal_wasm.wasm');
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, binary);
