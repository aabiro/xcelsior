#!/usr/bin/env node
/**
 * Re-cut the MCP launch-kit images that show the tool count or product copy.
 *
 * The images were designed on a canvas; four of them draw numbers that come
 * from api/mcp/tool-surface.json, and two carry product copy that has to say
 * what Xcelsior sells (on-demand GPUs at one published rate per model). The
 * copy lives in COPY below, so a change to what is sold is one edit here. Three say the count rounded down to the ten
 * ("80+ tools", the floor prose uses), so they stay true as tools are added;
 * the tools/list screenshot lists every tool, so it shows the exact count, the
 * split and the grid. This script erases those regions in each PNG (1x and
 * @2x) and redraws them from the surface, with the fonts and positions
 * measured from the originals. Then it updates baked-in.json, which
 * tests/test_release_facts.py holds to the surface.
 *
 *   node scripts/build-mcp-launch-kit.mjs --date "22 NOV 2026" [--live tools.json]
 *
 * --date is the day printed on the tools/list screenshot. --live is a saved
 * tools/list result; when given, its tool names must equal the surface's or
 * nothing is written, and baked-in.json records the date as checked against
 * the live service. Without it, baked-in.json says the check is still owed.
 *
 * The screenshot's legend counts tools by their annotations: read-only,
 * destructive (destructiveHint), and the rest. Until 2026-11-24 the middle
 * group was labelled "confirm first", which stopped being true when every
 * customer write was marked destructive: not all of them take `confirm`.
 *
 * Run from api/frontend. CHROME_PATH overrides the Chromium binary.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FE = path.resolve(HERE, "..");
const ROOT = path.resolve(FE, "../..");
const KIT = process.env.MCP_KIT_DIR || path.join(FE, "public/brand-system/assets/social/mcp-launch");
const FONTS = {
  GeistKit: path.join(FE, "node_modules/next/dist/next-devtools/server/font/geist-latin.woff2"),
  GeistMonoKit: path.join(FE, "public/brand-system/GeistMono-Regular.ttf"),
};

function arg(name) {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : undefined;
}

const date = arg("--date");
if (!date || !/^\d{2} [A-Z]{3} \d{4}$/.test(date)) {
  console.error('Pass --date "DD MON YYYY", the day printed on the tools/list screenshot.');
  process.exit(2);
}

const surface = JSON.parse(fs.readFileSync(path.join(ROOT, "api/mcp/tool-surface.json"), "utf8")).tools;
const tools = [...surface].sort((a, b) => a.name.localeCompare(b.name));
const live = arg("--live");
if (live) {
  const body = JSON.parse(fs.readFileSync(live, "utf8"));
  const names = (body.result?.tools ?? body.tools ?? []).map((t) => t.name).sort();
  const expected = tools.map((t) => t.name);
  if (JSON.stringify(names) !== JSON.stringify(expected)) {
    console.error("The live tools/list differs from tool-surface.json; deploy first.");
    process.exit(1);
  }
}
const kind = (t) =>
  t.annotations?.readOnlyHint ? "readOnly" : t.annotations?.destructiveHint ? "destructive" : "other";
const count = tools.length;
// The same rule as mcp_tool_count_floor() in core/release_facts.py.
const floor = Math.floor(count / 10) * 10;
const split = { readOnly: 0, destructive: 0, other: 0 };
for (const t of tools) split[kind(t)] += 1;
if (count > 999) throw new Error("the headline is laid out for at most three digits");

// Every coordinate is in @2x pixels, measured from the originals; 1x halves them.
const SANS = "GeistKit";
const MONO = "GeistMonoKit";
const SLATE = "rgb(132,146,166)";
const ROWS = 23;
const DOT = { readOnly: "rgb(0,212,255)", destructive: "rgb(245,158,11)", other: "rgb(70,86,111)" };

// Product copy drawn into the images. Each line has to fit the width the
// original line had; the script refuses to write an image whose copy overflows.
const COPY = {
  discover: ["Live GPU inventory at one", "published rate, by model,", "VRAM and region."],
  launch: ["On-demand by the second, or", "a git repo as a training job."],
  chip: "One rate per GPU",
};
// Card body text, measured from the originals: Geist 350 at 44 px (@2x), lines
// 62.5 px apart, in the card's own text colour.
const BODY = { font: [350, 44, SANS], color: "rgb(183,194,211)", pitch: 62.5, baseline: 796 };
const bodyLines = (lines, x, maxWidth) =>
  lines.map((s, i) => ({ s, x, y: BODY.baseline + BODY.pitch * i, font: BODY.font, color: BODY.color, maxWidth }));

const IMAGES = [
  {
    file: "x/header-1500x500",
    // Wide enough for the "+": a re-cut must erase what the last one drew.
    erase: [[1550, 215, 2240, 285]],
    text: [{ s: `${floor}+ tools · any MCP client`, x: 1559, y: 266, font: [400, 54.5, SANS], color: SLATE }],
  },
  {
    file: "github/social-preview-1280x640",
    erase: [
      [240, 1066, 760, 1124],
      [836, 1066, 1352, 1124], // the second chip, inside its border (814 to 1373)
    ],
    // 45.5, not the original 48: the "+" would otherwise run into the chip's border.
    text: [
      { s: `Hosted MCP · ${floor}+ tools`, x: 248, y: 1112, font: [500, 45.5, SANS], color: "rgb(213,221,232)" },
      { s: COPY.chip, center: [816, 1371], y: 1112, font: [500, 47, SANS], color: "rgb(213,221,232)", maxWidth: 476 },
    ],
  },
  {
    file: "producthunt/gallery-4-capabilities-1270x760",
    erase: [
      [630, 122, 930, 170],
      [190, 755, 850, 940], // the Discover card's body
      [1712, 755, 2378, 940], // the Launch card's body
    ],
    text: [
      { s: `${floor}+ TOOLS`, x: 645, y: 159, font: [400, 37, MONO], ls: 6, color: SLATE },
      ...bodyLines(COPY.discover, 203, 600),
      ...bodyLines(COPY.launch, 1726, 620),
    ],
  },
  {
    file: "screenshots/mcp-tools-list-1270x760",
    erase: [
      [975, 84, 1300, 128], // capture date
      [80, 155, 1310, 265], // headline
      [1360, 330, 2430, 376], // the legend
      [120, 425, 2420, 1405], // the grid
    ],
    text: [
      { s: date, x: 983, y: 119, font: [400, 37, MONO], ls: 6, color: SLATE },
      { s: `${count} tools`, x: 88, y: 240, font: [600, 96, SANS], ls: -4, color: "rgb(232,237,245)", then: { s: " your agent can call.", color: SLATE } },
    ],
    // Right-aligned to where the original legend ended.
    legend: {
      right: 2410,
      y: 362,
      items: [
        { s: `read-only ${split.readOnly}`, dot: DOT.readOnly },
        { s: `destructive ${split.destructive}`, dot: DOT.destructive },
        { s: `other ${split.other}`, dot: DOT.other },
      ],
    },
    grid: tools.map((t) => ({ name: t.name, dot: DOT[kind(t)] })),
  },
];
if (tools.length > ROWS * 4) throw new Error(`the grid holds ${ROWS * 4} tools`);

const browser = await chromium.launch(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {});
const page = await browser.newPage();
await page.setContent("<html><body></body></html>");
const fonts = Object.fromEntries(
  Object.entries(FONTS).map(([family, file]) => [family, fs.readFileSync(file).toString("base64")]),
);

for (const image of IMAGES) {
  for (const scale of [2, 1]) {
    const file = path.join(KIT, `${image.file}${scale === 2 ? "@2x" : ""}.png`);
    const png = fs.readFileSync(file).toString("base64");
    const out = await page.evaluate(
      async ({ png, image, scale, fonts, ROWS }) => {
        for (const [family, b64] of Object.entries(fonts)) {
          const face = new FontFace(family, `url(data:font/woff2;base64,${b64})`, { weight: "100 900" });
          await face.load();
          document.fonts.add(face);
        }
        const k = scale / 2;
        const img = new Image();
        img.src = `data:image/png;base64,${png}`;
        await img.decode();
        const canvas = document.createElement("canvas");
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0);

        // Erase: each column blends from the row above the box to the row below,
        // so a background gradient carries through.
        for (const box of image.erase) {
          const [x0, y0, x1, y1] = box.map((v) => Math.round(v * k));
          const w = x1 - x0;
          const h = y1 - y0;
          const top = ctx.getImageData(x0, y0 - 1, w, 1).data;
          const bottom = ctx.getImageData(x0, y1, w, 1).data;
          const fill = ctx.createImageData(w, h);
          for (let y = 0; y < h; y++) {
            const t = (y + 1) / (h + 1);
            for (let x = 0; x < w; x++) {
              for (let c = 0; c < 4; c++) {
                fill.data[(y * w + x) * 4 + c] = Math.round(top[x * 4 + c] * (1 - t) + bottom[x * 4 + c] * t);
              }
            }
          }
          ctx.putImageData(fill, x0, y0);
        }

        const draw = ({ s, x, y, font, ls = 0, color, then, center, maxWidth }) => {
          const [weight, size, family] = font;
          ctx.font = `${weight} ${size * k}px ${family}`;
          ctx.letterSpacing = `${ls * k}px`;
          ctx.textBaseline = "alphabetic";
          ctx.fillStyle = color;
          const measured = ctx.measureText(s).width / k;
          if (maxWidth && measured > maxWidth) throw new Error(`"${s}" is ${Math.round(measured)} px wide; ${maxWidth} fit`);
          if (center) x = center[0] + (center[1] - center[0] - measured) / 2;
          ctx.fillText(s, x * k, y * k);
          if (then) {
            const width = ctx.measureText(s).width;
            ctx.fillStyle = then.color;
            ctx.fillText(then.s, x * k + width, y * k);
          }
        };
        for (const item of image.text) draw(item);

        if (image.legend) {
          const font = [400, 32, "GeistMonoKit"];
          ctx.font = `400 ${32 * k}px GeistMonoKit`;
          ctx.letterSpacing = "0px";
          // Measured from the original: dot centre to text 27, text end to the
          // next dot centre 58, dot radius 7, dot centre 11.5 above the baseline.
          const widths = image.legend.items.map((item) => ctx.measureText(item.s).width / k);
          const total = widths.reduce((a, w) => a + 27 + w, 0) + 58 * (widths.length - 1);
          let x = image.legend.right - total;
          image.legend.items.forEach((item, i) => {
            ctx.fillStyle = item.dot;
            ctx.beginPath();
            ctx.arc(x * k, (image.legend.y - 11.5) * k, 7 * k, 0, Math.PI * 2);
            ctx.fill();
            draw({ s: item.s, x: x + 27, y: image.legend.y, font, color: "rgb(183,194,211)" });
            x += 27 + widths[i] + 58;
          });
        }

        if (image.grid) {
          const columns = [166, 756, 1362, 1951];
          image.grid.forEach((tool, i) => {
            const x = columns[Math.floor(i / ROWS)];
            const y = 458 + 42 * (i % ROWS);
            ctx.fillStyle = tool.dot;
            ctx.beginPath();
            ctx.arc((x - 24.5) * k, (y - 10.5) * k, 6 * k, 0, Math.PI * 2);
            ctx.fill();
            draw({ s: tool.name, x, y, font: [400, 28, "GeistMonoKit"], color: "rgb(213,221,232)" });
          });
        }
        return canvas.toDataURL("image/png").split(",")[1];
      },
      { png, image, scale, fonts, ROWS },
    );
    fs.writeFileSync(file, Buffer.from(out, "base64"));
    console.log("wrote", path.relative(FE, file));
  }
}
await browser.close();

const bakedPath = path.join(KIT, "baked-in.json");
const baked = JSON.parse(fs.readFileSync(bakedPath, "utf8"));
baked.mcpToolCountFloor.value = floor;
baked.toolsListSplit = {
  readOnly: split.readOnly,
  destructive: split.destructive,
  other: split.other,
  source: baked.toolsListSplit.source,
  images: baked.toolsListSplit.images,
  printedDate: date,
  checkedAgainstLive: live ? date : "not yet: run again with --live after deploying",
};
fs.writeFileSync(bakedPath, `${JSON.stringify(baked, null, 2)}\n`);
console.log(`baked-in.json: ${floor}+ tools, ${count} listed, split ${split.readOnly}/${split.destructive}/${split.other}`);
