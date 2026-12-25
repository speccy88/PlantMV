// The main app imports this module only after a database is selected.
import initSqlJs from './sql-wasm.js'
import { instant, validKey } from './data.js'

const header = 'SQLite format 3\0'
const toCell = (v) => {
  if (typeof v === 'bigint') {
    const n = Number(v)
    return Number.isSafeInteger(n) ? n : String(v)
  }
  if (v === null || typeof v === 'string' || Number.isFinite(v)) return v
  throw Error('unsupportedCell')
}

export async function openSQLite(buffer, wasmBinary) {
  const bytes = new Uint8Array(buffer)
  if (bytes.length < 100 || !Array.from(header).every((c, i) => bytes[i] === c.charCodeAt(0)))
    throw Error('file')
  const SQL = await initSqlJs({
    wasmBinary,
    locateFile: () => new URL('./sqlite.wasm', import.meta.url).href,
  })
  const db = new SQL.Database(bytes)
  let closed = false
  function close() {
    if (!closed) {
      closed = true
      db.close()
    }
  }
  try {
    db.run('PRAGMA trusted_schema=OFF; PRAGMA query_only=ON;')
    // table_list identifies views, virtual tables and their shadow tables separately.
    const objects = db.exec('PRAGMA main.table_list')[0].values
    const tables = Object.freeze(
      objects
        .filter(
          ([schema, name, type]) =>
            schema === 'main' && type === 'table' && !/^sqlite_/i.test(name) && !name.includes('\0'),
        )
        .map((r) => r[1])
        .sort(),
    )
    if (!tables.length) throw Error('empty')
    function read(name) {
      if (closed || !tables.includes(name)) throw Error('table')
      const quoted = '"' + name.replaceAll('"', '""') + '"'
      const stmt = db.prepare('SELECT * FROM main.' + quoted)
      try {
        const columns = stmt.getColumnNames()
        if (!columns.length || !columns.every(validKey)) throw Error('columns')
        const rows = []
        while (stmt.step()) {
          const cells = stmt.get(null, { useBigInt: true })
          const row = {}
          columns.forEach((k, i) => {
            row[k] = toCell(cells[i])
          })
          rows.push(row)
        }
        if (!rows.length) throw Error('empty')
        // Keep SQLite TEXT intact, including leading zeros and literal "NA" strings.
        const time =
          columns.find(
            (k) =>
              rows.some((r) => r[k] != null) &&
              rows.every((r) => r[k] == null || Number.isFinite(instant(r[k]))),
          ) ?? null
        if (time)
          for (const row of rows)
            if (row[time] != null) row[time] = new Date(instant(row[time])).toISOString()
        return { columns, rows, time }
      } finally {
        stmt.free()
      }
    }
    return { tables, read, close }
  } catch (e) {
    close()
    throw e
  }
}
