// Coding-agent registry and detection primitives.
//
// This is the single source of truth for the agents Respan can configure.
// commands/setup/index.ts and commands/setup/doctor.ts previously maintained
// parallel copies of this metadata.

import * as fs from 'node:fs';
import * as path from 'node:path';

export type CliTool = 'claude-code' | 'cursor' | 'codex-cli' | 'gemini-cli' | 'opencode';

export interface ToolMeta {
  name: string;
  binary: string;
  description: string;
  configDirs: string[];
}

export const CLI_TOOLS: Record<CliTool, ToolMeta> = {
  'claude-code': {
    name: 'Claude Code',
    binary: 'claude',
    description: 'Anthropic\'s coding agent',
    configDirs: ['~/.claude', '.claude'],
  },
  'cursor': {
    name: 'Cursor',
    binary: 'cursor',
    description: 'AI-powered code editor',
    configDirs: ['.cursor', '.cursorrc'],
  },
  'codex-cli': {
    name: 'Codex CLI',
    binary: 'codex',
    description: 'OpenAI\'s coding agent',
    configDirs: ['~/.codex', '.codex'],
  },
  'gemini-cli': {
    name: 'Gemini CLI',
    binary: 'gemini',
    description: 'Google\'s coding agent',
    configDirs: ['~/.gemini', '.gemini'],
  },
  'opencode': {
    name: 'OpenCode',
    binary: 'opencode',
    description: 'Open-source coding agent',
    configDirs: ['.opencode'],
  },
};

export interface DetectionSignal {
  tool: CliTool;
  onPath: boolean;
  hasConfigDir: boolean;
  reason: string;
}

export function isBinaryInstalled(binary: string): boolean {
  if (!binary || /[/\\\0]/.test(binary)) return false;
  const pathEnv = process.env.PATH || '';
  if (!pathEnv) return false;
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  const isWin = process.platform === 'win32';
  const exts = isWin
    ? (process.env.PATHEXT || '.COM;.EXE;.BAT;.CMD').split(';').filter(Boolean)
    : [''];

  for (const dir of dirs) {
    for (const ext of exts) {
      const hasExt = isWin && binary.toLowerCase().endsWith(ext.toLowerCase());
      const candidate = path.join(dir, hasExt ? binary : `${binary}${ext}`);
      try {
        const stat = fs.statSync(candidate);
        if (!stat.isFile()) continue;
        if (!isWin) {
          fs.accessSync(candidate, fs.constants.X_OK);
        }
        return true;
      } catch {
        // Not found or not executable
      }
    }
  }
  return false;
}

export function detectAgents(projectRoot: string, home: string): DetectionSignal[] {
  const signals: DetectionSignal[] = [];

  for (const [id, meta] of Object.entries(CLI_TOOLS)) {
    const onPath = isBinaryInstalled(meta.binary);
    const hasConfigDir = meta.configDirs.some((dir) => {
      const resolved = dir.startsWith('~')
        ? path.join(home, dir.slice(1))
        : dir.startsWith('.')
          ? path.join(projectRoot, dir)
          : dir;
      return fs.existsSync(resolved);
    });

    const reasons: string[] = [];
    if (onPath) reasons.push('binary on PATH');
    if (hasConfigDir) reasons.push('config directory found');

    signals.push({
      tool: id as CliTool,
      onPath,
      hasConfigDir,
      reason: reasons.length > 0 ? reasons.join(', ') : 'not detected',
    });
  }

  return signals;
}
