import { Flags } from '@oclif/core';
import { BaseCommand } from '../../lib/base-command.js';
import { createEvaluator } from '../../lib/evaluators-api.js';

export default class EvaluatorsCreate extends BaseCommand {
  static description = 'Create a new evaluator';
  static flags = {
    ...BaseCommand.baseFlags,
    name: Flags.string({ description: 'Evaluator name', required: true }),
    kind: Flags.string({ description: 'Evaluator kind: llm, code or human', aliases: ['type'] }),
    description: Flags.string({ description: 'Evaluator description' }),
    config: Flags.string({ description: 'Evaluator fields as JSON string (score_value_type, llm_config, ...)' }),
  };

  async run(): Promise<void> {
    const { flags } = await this.parse(EvaluatorsCreate);
    this.globalFlags = flags;
    try {
      let extra: Record<string, unknown> = {};
      if (flags.config) {
        try {
          extra = JSON.parse(flags.config);
        } catch {
          this.error('Invalid JSON for --config');
        }
      }
      // v1 named the kind `type`; v2 calls it `kind` and refuses `type`.
      const { type: legacyType, ...fields } = extra;
      const api = { authHeader: this.getAuthHeader(), baseUrl: this.getBaseUrl() };
      const data = await this.spin('Creating evaluator', () => createEvaluator(api, {
        ...fields,
        name: flags.name,
        kind: flags.kind ?? fields.kind ?? legacyType ?? 'llm',
        score_value_type: fields.score_value_type ?? 'numerical',
        ...(flags.description ? { description: flags.description } : {}),
      }));
      this.log(JSON.stringify(data, null, 2));
    } catch (error) {
      this.handleError(error);
    }
  }
}
