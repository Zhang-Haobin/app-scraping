import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [input, output] = process.argv.slice(2);
const tables = JSON.parse(await fs.readFile(input, "utf8"));
const workbook = Workbook.create({ defaultFont: "Helvetica Neue" });
const widths = {
  Questions: [27, 14, 24, 28, 35, 69, 36, 36, 36, 36, 36, 10, 75, 13, 38],
  Cases: [26, 15, 36, 32, 14, 38, 18, 16, 14, 38, 38, 38],
  Case_Pages: [26, 32, 9, 108, 38, 14, 38, 38, 16],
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
  for (const [column, width] of widths[name].entries()) {
    sheet.getRangeByIndexes(0, column, rows.length, 1).format.columnWidth = width;
  }
  const heading = sheet.getRangeByIndexes(0, 0, 1, columns);
  heading.format.fill = "#E7EDF5";
  heading.format.font = { name: "Helvetica Neue", size: 10, bold: true, color: "#1F344C" };
  heading.format.rowHeight = 28;
  sheet.freezePanes.freezeRows(1);
  sheet.showGridLines = false;
  for (let i = 1; i < rows.length; i++) {
    const lines = name === "Case_Pages" ? rows[i][3].split("\n").length : 4;
    sheet.getRangeByIndexes(i, 0, 1, columns).format.rowHeight = Math.min(400, Math.max(56, lines * 13));
  }
}
workbook.recalculate();
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);
const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(output));
for (const [name, rows] of Object.entries(tables)) {
  const sheet = reopened.worksheets.getItem(name);
  if (sheet.getCell(0, 0).values[0][0] !== rows[0][0]) throw new Error(`Malformed sheet ${name}`);
}
if (process.env.ESTATE_XLSX_PREVIEWS) {
  await fs.mkdir(process.env.ESTATE_XLSX_PREVIEWS, { recursive: true });
  const ranges = { Questions: "A1:G4", Cases: "A1:G2", Case_Pages: "A1:D2" };
  for (const name of Object.keys(tables)) {
    const blob = await reopened.render({ sheetName: name, range: ranges[name], scale: 1, format: "png" });
    await fs.writeFile(`${process.env.ESTATE_XLSX_PREVIEWS}/${name}.png`, new Uint8Array(await blob.arrayBuffer()));
  }
}
