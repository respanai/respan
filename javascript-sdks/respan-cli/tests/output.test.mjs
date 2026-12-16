import assert from 'node:assert/strict';
import test from 'node:test';

import { outputData } from '../dist/lib/output.js';

const csvCell = (value) => outputData([{ value }], 'csv').slice('value\n'.length);

test('CSV output escapes text a spreadsheet would run as a formula', () => {
  for (const text of ['=1+1', "=cmd|'/C calc'!A1", '+1+1', '-2+3', '@SUM(A1)', '\t=1+1', '  =1+1']) {
    assert.equal(csvCell(text), `'${text}`);
  }
  assert.equal(csvCell('=SUM(1,2)'), `"'=SUM(1,2)"`);
  assert.equal(csvCell('\r=1+1'), `"'\r=1+1"`);
});

test('CSV output escapes column names', () => {
  assert.equal(outputData([{ '=1+1': 'a' }], 'csv'), "'=1+1\na");
});

test('CSV output keeps numbers and ordinary text', () => {
  assert.equal(csvCell(-42), '-42');
  assert.equal(csvCell(-1.5e-7), '-1.5e-7');
  assert.equal(csvCell('-0.5'), '-0.5');
  assert.equal(csvCell('a=b'), 'a=b');
  assert.equal(csvCell(null), '');
});

test('JSON output is unchanged', () => {
  assert.deepEqual(JSON.parse(outputData([{ value: '=1+1' }], 'json')), [{ value: '=1+1' }]);
});
