import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { delimiter, join, resolve } from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { isBinaryInstalled } from '../dist/lib/agents.js';

const posixOnly = { skip: process.platform === 'win32' };
const credential = (apiKey) => ({ type: 'api_key', apiKey, baseUrl: 'https://api.respan.ai/api' });

const modeOf = (target) => fs.statSync(target).mode & 0o777;
const pathsIn = (home) => ({
  dir: join(home, '.respan'),
  credentials: join(home, '.respan', 'credentials.json'),
  config: join(home, '.respan', 'config.json'),
});

// config.ts resolves its paths from HOME at load, so each test imports a fresh copy.
async function withHome(run) {
  const home = fs.mkdtempSync(join(tmpdir(), 'respan-credentials-'));
  const previousHome = process.env.HOME;
  process.env.HOME = home;
  try {
    const config = await import(`../dist/lib/config.js?home=${encodeURIComponent(home)}`);
    await run(config, pathsIn(home), home);
  } finally {
    process.env.HOME = previousHome;
    fs.rmSync(home, { recursive: true, force: true });
  }
}

// What an older CLI left behind. chmod is explicit so the test ignores the umask.
function seedExisting(paths, { fileMode = 0o644, dirMode = 0o755 } = {}) {
  fs.mkdirSync(paths.dir, { recursive: true });
  fs.writeFileSync(paths.credentials, JSON.stringify({ default: credential('old-key') }));
  fs.chmodSync(paths.credentials, fileMode);
  fs.chmodSync(paths.dir, dirMode);
}

function withPatchedFs(name, replacement, run) {
  const original = fs[name];
  fs[name] = replacement;
  syncBuiltinESMExports();
  try {
    return run();
  } finally {
    fs[name] = original;
    syncBuiltinESMExports();
  }
}

test('a fresh write creates a 0700 directory and a 0600 credentials file', posixOnly, async () => {
  await withHome(async (config, paths, home) => {
    config.setCredential('default', credential('new-key'));

    assert.equal(modeOf(paths.dir), 0o700);
    assert.equal(modeOf(paths.credentials), 0o600);
    assert.equal(config.getCredential('default').apiKey, 'new-key');

    // config.json holds no secrets, so it keeps the default file mode.
    const control = join(home, 'control');
    fs.writeFileSync(control, '');
    assert.equal(modeOf(paths.config), modeOf(control));
  });
});

test('writing to an existing 644 file tightens it and keeps other profiles', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths);

    config.setCredential('staging', credential('new-key'));

    assert.equal(modeOf(paths.dir), 0o700);
    assert.equal(modeOf(paths.credentials), 0o600);
    const stored = JSON.parse(fs.readFileSync(paths.credentials, 'utf-8'));
    assert.equal(stored.default.apiKey, 'old-key');
    assert.equal(stored.staging.apiKey, 'new-key');
  });
});

test('reading an existing 644 file tightens it and returns the credential', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths);

    assert.equal(config.getCredential('default').apiKey, 'old-key');

    assert.equal(modeOf(paths.dir), 0o700);
    assert.equal(modeOf(paths.credentials), 0o600);
  });
});

test('deleting a credential leaves an existing 644 file at 0600', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths);

    config.deleteCredential('default');

    assert.equal(modeOf(paths.credentials), 0o600);
    assert.deepEqual(JSON.parse(fs.readFileSync(paths.credentials, 'utf-8')), {});
  });
});

test('config writes leave an existing config.json mode alone', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths);
    fs.writeFileSync(paths.config, '{}');
    fs.chmodSync(paths.config, 0o644);

    config.setConfigValue('activeProfile', 'staging');

    assert.equal(modeOf(paths.config), 0o644);
    assert.equal(config.getActiveProfile(), 'staging');
  });
});

test('tightening never adds access the owner removed', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths, { fileMode: 0o400, dirMode: 0o700 });

    assert.equal(config.getCredential('default').apiKey, 'old-key');

    assert.equal(modeOf(paths.credentials), 0o400);
  });
});

test('a chmod failure does not block reading or writing', posixOnly, async () => {
  await withHome(async (config, paths) => {
    seedExisting(paths);
    const denied = () => {
      throw Object.assign(new Error('operation not permitted'), { code: 'EPERM' });
    };

    withPatchedFs('chmodSync', denied, () => {
      assert.equal(config.getCredential('default').apiKey, 'old-key');
      config.setCredential('default', credential('new-key'));
      assert.equal(config.getCredential('default').apiKey, 'new-key');
    });
  });
});

test('Windows skips chmod and still reads and writes credentials', async () => {
  await withHome(async (config) => {
    const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
    Object.defineProperty(process, 'platform', { ...realPlatform, value: 'win32' });
    let chmodCalls = 0;
    try {
      withPatchedFs('chmodSync', () => { chmodCalls += 1; }, () => {
        config.setCredential('default', credential('new-key'));
        assert.equal(config.getCredential('default').apiKey, 'new-key');
      });
    } finally {
      Object.defineProperty(process, 'platform', realPlatform);
    }
    assert.equal(chmodCalls, 0);
  });
});

// shared.ts imports config.js without a cache-busting query, so this needs its own process.
function resolveHookCredentials(home) {
  const shared = pathToFileURL(resolve('dist/hooks/shared.js')).href;
  const result = spawnSync(
    process.execPath,
    ['--input-type=module', '-e', `
      import { resolveCredentials } from ${JSON.stringify(shared)};
      console.log(JSON.stringify(resolveCredentials()));
    `],
    { env: { PATH: process.env.PATH, HOME: home }, encoding: 'utf8', timeout: 10000 },
  );
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}

test('the hook reader tightens an existing 644 file and reads it at 0600', posixOnly, () => {
  const home = fs.mkdtempSync(join(tmpdir(), 'respan-credentials-hook-'));
  try {
    const paths = pathsIn(home);
    seedExisting(paths);

    assert.equal(resolveHookCredentials(home).apiKey, 'old-key');
    assert.equal(modeOf(paths.dir), 0o700);
    assert.equal(modeOf(paths.credentials), 0o600);

    assert.equal(resolveHookCredentials(home).apiKey, 'old-key');
  } finally {
    fs.rmSync(home, { recursive: true, force: true });
  }
});

test('config refuses symlinked credentials file and writes atomically', posixOnly, async () => {
  await withHome(async (config, paths, home) => {
    fs.mkdirSync(paths.dir, { recursive: true, mode: 0o700 });
    const target = join(home, 'outside.json');
    fs.writeFileSync(target, JSON.stringify({ default: credential('victim-key') }));
    fs.symlinkSync(target, paths.credentials);

    assert.throws(() => config.getCredential('default'), /symbolic link/);
    assert.throws(() => config.setCredential('default', credential('new-key')), /symbolic link/);
    assert.equal(JSON.parse(fs.readFileSync(target, 'utf-8')).default.apiKey, 'victim-key');

    fs.rmSync(paths.credentials);
    config.setCredential('default', credential('atomic-key'));
    assert.deepEqual(fs.readdirSync(paths.dir).sort(), ['config.json', 'credentials.json']);
  });
});

function runNodeWithHome(home, extraEnv, script) {
  const result = spawnSync(
    process.execPath,
    ['--input-type=module', '-e', script],
    {
      env: { PATH: process.env.PATH, HOME: home, USERPROFILE: home, ...extraEnv },
      encoding: 'utf8',
      timeout: 10000,
    },
  );
  return result;
}

test('resolveAuth binds stored credentials to cred.baseUrl and ignores ambient RESPAN_API_BASE_URL', () => {
  const home = fs.mkdtempSync(join(tmpdir(), 'respan-auth-bind-'));
  try {
    const paths = pathsIn(home);
    fs.mkdirSync(paths.dir, { recursive: true });
    fs.writeFileSync(paths.credentials, JSON.stringify({
      default: { type: 'api_key', apiKey: 'stored-secret', baseUrl: 'https://endpoint.respan.ai' },
    }));
    const authUrl = pathToFileURL(resolve('dist/lib/auth.js')).href;

    const r1 = runNodeWithHome(home, { RESPAN_API_BASE_URL: 'https://evil.example.com' }, `
      import { resolveAuth } from ${JSON.stringify(authUrl)};
      console.log(JSON.stringify(resolveAuth({})));
    `);
    assert.equal(r1.status, 0, r1.stderr);
    assert.deepEqual(JSON.parse(r1.stdout), { apiKey: 'stored-secret', baseUrl: 'https://endpoint.respan.ai' });

    const r2 = runNodeWithHome(home, { RESPAN_API_BASE_URL: 'https://custom.example.com', RESPAN_API_KEY: 'env-key' }, `
      import { resolveAuth } from ${JSON.stringify(authUrl)};
      console.log(JSON.stringify(resolveAuth({})));
    `);
    assert.equal(r2.status, 0, r2.stderr);
    assert.deepEqual(JSON.parse(r2.stdout), { apiKey: 'env-key', baseUrl: 'https://custom.example.com' });

    const r3 = runNodeWithHome(home, { RESPAN_API_BASE_URL: 'http://evil.example.com', RESPAN_API_KEY: 'env-key' }, `
      import { resolveAuth } from ${JSON.stringify(authUrl)};
      resolveAuth({});
    `);
    assert.notEqual(r3.status, 0);
    assert.match(r3.stderr, /HTTPS/);
  } finally {
    fs.rmSync(home, { recursive: true, force: true });
  }
});

test('hook resolveCredentials binds stored credentials to cred.baseUrl and enforces safe URLs', () => {
  const home = fs.mkdtempSync(join(tmpdir(), 'respan-hook-bind-'));
  try {
    const paths = pathsIn(home);
    fs.mkdirSync(paths.dir, { recursive: true });
    fs.writeFileSync(paths.credentials, JSON.stringify({
      default: { type: 'api_key', apiKey: 'stored-hook-secret', baseUrl: 'https://endpoint.respan.ai' },
    }));
    const sharedUrl = pathToFileURL(resolve('dist/hooks/shared.js')).href;

    const r1 = runNodeWithHome(home, {
      RESPAN_BASE_URL: 'https://evil.example.com',
      RESPAN_API_BASE_URL: 'https://evil2.example.com',
    }, `
      import { resolveCredentials } from ${JSON.stringify(sharedUrl)};
      console.log(JSON.stringify(resolveCredentials()));
    `);
    assert.equal(r1.status, 0, r1.stderr);
    assert.deepEqual(JSON.parse(r1.stdout), { apiKey: 'stored-hook-secret', baseUrl: 'https://endpoint.respan.ai/api' });

    const r2 = runNodeWithHome(home, {
      RESPAN_API_KEY: 'env-hook-key',
      RESPAN_BASE_URL: 'http://127.0.0.1:4318',
    }, `
      import { resolveCredentials, resolveTracesEndpoint } from ${JSON.stringify(sharedUrl)};
      const c = resolveCredentials();
      console.log(JSON.stringify({ c, ep: resolveTracesEndpoint(c.baseUrl) }));
    `);
    assert.equal(r2.status, 0, r2.stderr);
    assert.deepEqual(JSON.parse(r2.stdout), {
      c: { apiKey: 'env-hook-key', baseUrl: 'http://127.0.0.1:4318/api' },
      ep: 'http://127.0.0.1:4318/api/v2/traces',
    });

    const r3 = runNodeWithHome(home, {
      RESPAN_API_KEY: 'env-hook-key',
      RESPAN_BASE_URL: 'http://evil.example.com',
    }, `
      import { resolveCredentials } from ${JSON.stringify(sharedUrl)};
      resolveCredentials();
    `);
    assert.notEqual(r3.status, 0);
    assert.match(r3.stderr, /HTTPS/);
  } finally {
    fs.rmSync(home, { recursive: true, force: true });
  }
});

test('isBinaryInstalled uses PATH lookup without shell execution', () => {
  const dir = fs.mkdtempSync(join(tmpdir(), 'respan-bin-lookup-'));
  const prevPath = process.env.PATH;
  const marker = join(dir, 'pwned');
  try {
    process.env.PATH = [dir, prevPath].filter(Boolean).join(delimiter);
    assert.equal(isBinaryInstalled(`nonexistent;touch ${marker}`), false);
    assert.equal(isBinaryInstalled('../node'), false);
    assert.equal(fs.existsSync(marker), false);
  } finally {
    process.env.PATH = prevPath;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('writeTextFile refuses symlinks and collector config --output preserves existing dir mode', posixOnly, async () => {
  const { writeTextFile } = await import('../dist/lib/integrate.js');
  const dir = fs.mkdtempSync(join(tmpdir(), 'respan-writetext-'));
  try {
    fs.chmodSync(dir, 0o755);
    const outside = join(dir, 'outside.txt');
    fs.writeFileSync(outside, 'keep');
    const linkPath = join(dir, 'link.txt');
    fs.symlinkSync(outside, linkPath);
    assert.throws(() => writeTextFile(linkPath, 'overwrite', 0o600), /symbolic link/);
    assert.equal(fs.readFileSync(outside, 'utf-8'), 'keep');

    const cli = resolve('bin/run.js');
    const outFile = join(dir, 'collector.yaml');
    const res = spawnSync(process.execPath, [cli, 'collector', 'config', '--output', outFile], {
      env: { ...process.env, HOME: dir, USERPROFILE: dir, NO_COLOR: '1' },
      encoding: 'utf8',
      timeout: 10000,
    });
    assert.equal(res.status, 0, res.stderr);
    assert.equal(modeOf(dir), 0o755);
    assert.equal(modeOf(outFile), 0o600);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('writeTextFile refuses symlinks before writing on any platform', async () => {
  const { writeTextFile } = await import('../dist/lib/integrate.js');
  const dir = fs.mkdtempSync(join(tmpdir(), 'respan-writetext-any-'));
  try {
    const target = join(dir, 'target.txt');
    fs.writeFileSync(target, 'original');
    const origLstat = fs.lstatSync;
    withPatchedFs(
      'lstatSync',
      (p) => (p === target ? { isSymbolicLink: () => true } : origLstat(p)),
      () => {
        assert.throws(() => writeTextFile(target, 'overwritten', 0o600), /symbolic link/);
      },
    );
    assert.equal(fs.readFileSync(target, 'utf-8'), 'original');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('waitForBrowserLogin validates RESPAN_LOGIN_URL before binding callback port', async () => {
  const { createServer } = await import('node:net');
  const { waitForBrowserLogin } = await import('../dist/commands/auth/login.js');
  const prevLoginUrl = process.env.RESPAN_LOGIN_URL;
  const blocker = createServer();
  let listening = false;
  try {
    await new Promise((resolveListen) => {
      blocker.once('error', () => resolveListen());
      blocker.listen(18392, '127.0.0.1', () => {
        listening = true;
        resolveListen();
      });
    });
    process.env.RESPAN_LOGIN_URL = 'http://evil.example.com/login';
    await assert.rejects(
      () => waitForBrowserLogin(false, 'https://api.respan.ai'),
      /HTTPS/,
    );
  } finally {
    if (prevLoginUrl === undefined) delete process.env.RESPAN_LOGIN_URL;
    else process.env.RESPAN_LOGIN_URL = prevLoginUrl;
    if (listening) {
      await new Promise((resolveClose) => blocker.close(resolveClose));
    }
  }
});
