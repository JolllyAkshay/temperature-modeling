// Pictures of the page for the pull request: phone and desktop, before and
// after asking one question. Run by the agent_history workflow with the API
// and the built page already serving.
//   node scripts/screenshot.mjs http://localhost:4173 out/
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

const [url, out = "screenshots"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();

for (const [name, viewport] of [["phone", { width: 390, height: 844 }], ["desktop", { width: 1200, height: 900 }]]) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 2 });
  await page.goto(url);
  await page.waitForSelector(".recharts-line", { timeout: 30000 }).catch(() => {});
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${out}/${name}-1-chart.png`, fullPage: true });
  const first = page.locator(".suggest button").first();
  if (await first.count()) {
    await first.click();
    await page.waitForSelector(".qa", { timeout: 60000 }).catch(() => {});
    await page.waitForTimeout(500);
    await page.screenshot({ path: `${out}/${name}-2-answer.png`, fullPage: true });
  }
  await page.close();
}
await browser.close();
console.log("screenshots written to", out);
