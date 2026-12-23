import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [input, output] = process.argv.slice(2);
const tables = JSON.parse(await fs.readFile(input, "utf8"));
const workbook = Workbook.create({ defaultFont: "Helvetica Neue" });
const widths = {
  Questions: [8, 28, 52, 28, 28, 28, 28, 28, 8, 60, 12, 12, 12, 28, 24, 28],
  Cases: [10, 30, 8, 10, 12, 12, 28, 28, 42],
  Case_Pages: [30, 8, 84, 12, 12, 42, 28, 28],
};
for (const [name, rows] of Object.entries(tables)) {
  const sheet = workbook.worksheets.add(name);
  const columns = rows[0].length;
  const area = sheet.getRangeByIndexes(0, 0, rows.length, columns);
  area.values = rows.map(row => row.map(value =>
    typeof value === "string" && value.startsWith("=") ? `'${value}` : value));
  area.format.font = { name: "Helvetica Neue", size: 10, color: "#263443" };
  area.format.verticalAlignment = "top";
  area.format.wrapText = true;
  const colWidths = widths[name] || Array(columns).fill(24);
  for (const [column, width] of colWidths.entries()) {
    sheet.getRangeByIndexes(0, column, rows.length, 1).format.columnWidth = width;
  }
  const heading = sheet.getRangeByIndexes(0, 0, 1, columns);
  heading.format.fill = "#E7EDF5";
  heading.format.font = { name: "Helvetica Neue", size: 10, bold: true, color: "#1F344C" };
  heading.format.rowHeight = 28;
  sheet.freezePanes.freezeRows(1);
  sheet.showGridLines = false;
  for (let i = 1; i < rows.length; i++) {
    const bodyCol = name === "Case_Pages" ? 2 : 9;
    const text = String(rows[i][bodyCol] ?? "");
    const lines = Math.max(3, text.split("\n").length);
    sheet.getRangeByIndexes(i, 0, 1, columns).format.rowHeight = Math.min(360, Math.max(48, lines * 13));
  }
}
workbook.recalculate();
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);
const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for (const [name, rows] of Object.entries(tables)) {
  const sheet = reopened.worksheets.getItem(name);
  if (sheet.getCell(0, 0).values[0][0] !== rows[0][0]) throw new Error(`Malformed sheet ${name}`);
}
