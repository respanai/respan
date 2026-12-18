import { Args, Flags } from '@oclif/core';
import { BaseCommand } from '../../lib/base-command.js';
import { runEvaluator } from '../../lib/evaluators-api.js';

export default class EvaluatorsRun extends BaseCommand {
  static description = 'Run a saved llm or code evaluator on one set of inputs (nothing is stored)';
  static args = { id: Args.string({ description: 'Evaluator ID', required: true }) };
  static flags = {
    ...BaseCommand.baseFlags,
    inputs: Flags.string({
      description: 'Inputs as JSON string: {"input": ..., "output": ..., "metrics": {}, "metadata": {}}',
      required: true,
    }),
    version: Flags.integer({ description: 'Committed version to run (default: the draft)' }),
    params: Flags.string({ description: 'Additional body fields as JSON string (e.g. generation_method)' }),
  };

  async run(): Promise<void> {
    const { args, flags } = await this.parse(EvaluatorsRun);
    this.globalFlags = flags;
    try {
      let inputs: unknown;
      let extra: Record<string, unknown> = {};
      try {
        inputs = JSON.parse(flags.inputs);
      } catch {
        this.error('Invalid JSON for --inputs');
      }
      if (flags.params) {
        try {
          extra = JSON.parse(flags.params);
        } catch {
          this.error('Invalid JSON for --params');
        }
      }
      const api = { authHeader: this.getAuthHeader(), baseUrl: this.getBaseUrl() };
      const data = await this.spin('Running evaluator', () => runEvaluator(api, args.id, {
        ...extra,
        inputs,
        ...(flags.version !== undefined ? { version: flags.version } : {}),
      }));
      this.log(JSON.stringify(data, null, 2));
    } catch (error) {
      this.handleError(error);
    }
  }
}
