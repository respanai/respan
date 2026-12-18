import { Args } from '@oclif/core';
import { BaseCommand } from '../../lib/base-command.js';
import { getEvaluator } from '../../lib/evaluators-api.js';

export default class EvaluatorsGet extends BaseCommand {
  static description = 'Get a specific evaluator';
  static args = { id: Args.string({ description: 'Evaluator ID', required: true }) };
  static flags = { ...BaseCommand.baseFlags };

  async run(): Promise<void> {
    const { args, flags } = await this.parse(EvaluatorsGet);
    this.globalFlags = flags;
    try {
      const api = { authHeader: this.getAuthHeader(), baseUrl: this.getBaseUrl() };
      const data = await this.spin('Fetching evaluator', () => getEvaluator(api, args.id));
      this.log(JSON.stringify(data, null, 2));
    } catch (error) {
      this.handleError(error);
    }
  }
}
