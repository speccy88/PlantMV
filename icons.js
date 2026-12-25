const paths = {
  overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  data: 'M3 4h18v16H3zM3 9h18M3 14h18M9 9v11M15 9v11',
  prepare: 'M4 6h8m4 0h4M4 12h3m4 0h9M4 18h10m4 0h2 M12 4h4v4h-4zM7 10h4v4H7zM14 16h4v4h-4z',
  trends: 'M3 20V4m0 16h18M6 15l5-6 4 4 6-9',
  compare: 'M12 3v18M3 5h6v4H3zM15 5h4v4h-4zM5 14h4v4H5zM15 14h6v4h-6z',
  corr: 'M4 3v17h17M8 15h.1M10 10h.1M14 13h.1M17 7h.1M19 10h.1M13 6h.1',
  trials: 'M9 3h6M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M8 14h8',
  events: 'M3 17h18l-2-3V9a7 7 0 0 0-14 0v5zM10 21h4M12 2V1',
  pca: 'M3 8l9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5',
  models: 'M5 4h5v5H5zM14 15h5v5h-5zM5 15h5v5H5zM7 9v6m3-8h6v8M10 17h4',
  forecast: 'M2 17l5-6 4 3 3-4m2-2 1-1m2-2 2-2m0 0h-5m5 0v5M3 21h18',
  monitor: 'M2 12h5l3-9 4 18 3-9h5',
  energy: 'M14 2 4 14h7l-1 8 10-12h-7z',
  folder: 'M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2zM3 10h18',
  open: 'M9 6l6 6-6 6',
  down: 'M6 9l6 6 6-6',
  save: 'M4 3h13l4 4v14H3V3zM8 3v6h8V3M8 21v-7h8v7',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6',
  download: 'M12 3v13m-5-5 5 5 5-5M4 15v6h16v-6',
  menu: 'M3 6h18M3 12h18M3 18h18',
  close: 'M6 6l12 12M18 6 6 18',
  calendar: 'M3 5h18v16H3zM3 10h18M8 3v4m8-4v4',
  print: 'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6z',
  shield: 'M12 2 4 5v6q0 7 8 11 8-4 8-11V5zM8 12l3 3 5-6',
  filter: 'M3 5h18l-7 8v6l-4 2v-8z',
  help: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 5 2c-2 1-2 2-2 3m0 3h.01',
  db: 'M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',
}
export function icon(name, size = 18) {
  return (
    '<svg aria-hidden="true" width="' +
    size +
    '" height="' +
    size +
    '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="' +
    (name === 'corr' ? 2.5 : 1.75) +
    '" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>'
  )
}
