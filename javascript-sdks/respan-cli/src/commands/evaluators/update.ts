import { Args, Flags } from '@oclif/core';
import { BaseCommand } from '../../lib/base-command.js';
import { updateEvaluator } from '../../lib/evaluators-api.js';

export default class EvaluatorsUpdate extends BaseCommand {
  static description = 'Update an evaluator (edits its draft)';
  static args = { id: Args.string({ description: 'Evaluator ID', required: true }) };
  static flags = {
    ...BaseCommand.baseFlags,
    name: Flags.string({ description: 'Evaluator name' }),
    description: Flags.string({ description: 'Evaluator description' }),
    config: Flags.string({ description: 'Evaluator fields as JSON string' }),
  };

  async run(): Promise<void> {
    const { args, flags } = await this.parse(EvaluatorsUpdate);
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
      const api = { authHeader: this.getAuthHeader(), baseUrl: this.getBaseUrl() };
      const data = await this.spin('Updating evaluator', () => updateEvaluator(api, args.id, {
        ...extra,
        ...(flags.name ? { name: flags.name } : {}),
        ...(flags.description ? { description: flags.description } : {}),
      }));
      this.log(JSON.stringify(data, null, 2));
    } catch (error) {
      this.handleError(error);
    }
  }
}
