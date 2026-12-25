import test from 'node:test'
import assert from 'node:assert/strict'
import { validateProject, fromRecords } from '../web/projects.js'
import { parseText, apply } from '../web/data.js'

const project = {
  version: 'plantmv-web/1',
  name: 'Training',
  example: false,
  ...parseText('time,x,y\n2024-01-01,5,2\n2024-01-02,3,4'),
  steps: [
    { source: 'x', name: 'ratio', op: 'ratio', other: 'y' },
    { source: 'ratio', name: 'previous', op: 'lag', n: 1 },
  ],
  filters: [{ source: 'previous', op: 'present', reason: 'Compare consecutive days' }],
  settings: { overview: { target: 'x' }, models: { vars: ['x', 'ratio'], pct: 30 } },
  meta: { x: { label: 'Rate', unit: 't/h' } },
}

test('Project round-trip retains rows, transformations, filters, metadata and settings', () => {
  const decoded = validateProject(JSON.parse(JSON.stringify(project)))
  assert.deepEqual(decoded, project)
  assert.equal(apply(decoded).rows[0].previous, 2.5)
})

test('Reject invalid project schemas, nested keys, cells and commands', () => {
  const unsafe = JSON.parse('{"__proto__":{"bad":true}}')
  for (const change of [
    { version: 'x' },
    { name: ' ' },
    { columns: ['time', 'x', 'x'] },
    { rows: [] },
    { rows: [{ time: 'bad', x: 1, y: 2 }] },
    { rows: [{ time: null, x: {}, y: 2 }] },
    { time: 'unknown' },
    { meta: unsafe },
    { settings: { models: { nested: unsafe } } },
    { steps: [{ op: 'lag', source: 'x', name: 'future', n: -1 }] },
    { steps: [{ op: 'script', source: 'x', name: 'other' }] },
    { filters: [{ source: 'unknown', op: 'missing' }] },
    { filters: [{ source: 'x', op: 'run' }] },
  ])
    assert.throws(() => validateProject({ ...project, ...change }), /project/)
  assert.equal(Object.prototype.bad, undefined)
})

test('Flat Parquet rows preserve column order, dates, integers and missing values', () => {
  const stamp = new Date('2025-03-09T05:00:00Z')
  const parsed = fromRecords([
    { time: stamp, v: 10n },
    { v: null, time: null },
  ])
  assert.deepEqual(parsed.columns, ['time', 'v'])
  assert.equal(parsed.time, 'time')
  assert.deepEqual(parsed.rows, [
    { time: stamp.toISOString(), v: 10 },
    { time: null, v: null },
  ])
  assert.throws(() => fromRecords([{ a: 1 }, { b: 3 }]))
  assert.throws(() => fromRecords([{ nested: [1] }]))
})

test('SQLite imports ordinary tables only, preserves types and handles quoted names', async () => {
  const { readFileSync } = await import('node:fs')
  const { openSQLite } = await import('../web/sqlite.js')
  const { default: init } = await import('../web/sql-wasm.js')
  const wasmBinary = readFileSync(new URL('../web/sqlite.wasm', import.meta.url))
  const SQL = await init({ wasmBinary })
  const source = new SQL.Database()
  source.run(`
    CREATE TABLE "run ""A""" (code TEXT, when_utc TEXT, value REAL, id INTEGER, missing INTEGER);
    INSERT INTO "run ""A""" VALUES ('0008','2025-03-09T01:30:00-05:00',12.5,9007199254740993,NULL);
    CREATE TABLE samples (label TEXT, n INTEGER);
    INSERT INTO samples VALUES ('NA',17);
    CREATE VIEW summary AS SELECT n FROM samples;
    CREATE TABLE binaryData (v BLOB);
    INSERT INTO binaryData VALUES (X'1234');
    CREATE TABLE empty (v REAL);
  `)
  const file = source.export()
  source.close()
  const copy = file.slice()
  const db = await openSQLite(file, wasmBinary)
  assert.deepEqual(db.tables, ['binaryData', 'empty', 'run "A"', 'samples'])
  assert.deepEqual(db.read('run "A"'), {
    columns: ['code', 'when_utc', 'value', 'id', 'missing'],
    time: 'when_utc',
    rows: [
      {
        code: '0008',
        when_utc: '2025-03-09T06:30:00.000Z',
        value: 12.5,
        id: '9007199254740993',
        missing: null,
      },
    ],
  })
  assert.throws(() => db.read('summary'), /table/)
  assert.throws(() => db.read('missing'), /table/)
  assert.throws(() => db.read('empty'), /empty/)
  assert.throws(() => db.read('binaryData'), /unsupportedCell/)
  assert.deepEqual(db.read('samples').rows, [{ label: 'NA', n: 17 }])
  db.close()
  db.close()
  assert.throws(() => db.read('samples'), /table/)
  assert.deepEqual(file, copy)
  await assert.rejects(openSQLite(new Uint8Array(100), wasmBinary), /file/)
})
