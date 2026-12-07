import { test, expect } from "@playwright/test";
test("test_browser: compare real checkpoints, step logits, create a dataset and run a matched study", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Laboratory overview" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Compare models", exact: true }).click();
  await page.getByLabel("Input text").fill("A copper wire carries");
  await page.getByText("Generation settings", { exact: true }).click();
  await page.getByLabel("Maximum output tokens").fill("8");
  await page
    .getByRole("button", { name: "Compare models", exact: true })
    .click();
  await expect(page.locator(".response")).toHaveCount(2);
  await page.getByText("Record a human preference").click();
  await page
    .getByLabel("Selection criteria")
    .fill("Automated UI test fixture for preference recording.");
  await page.getByRole("button", { name: "Save preference pair" }).click();
  await expect(page.getByRole("alert")).toContainText("Preference pair saved");
  await page.getByRole("link", { name: "Token probabilities" }).click();
  await page.getByRole("button", { name: "Inspect probabilities" }).click();
  await expect(page.locator(".tokenbtn")).toHaveCount(32);
  const first = page.url();
  await page.locator(".tokenbtn").first().click();
  await expect(page).not.toHaveURL(first);
  await expect(page.locator(".tokenbtn")).toHaveCount(32);
  await page.getByRole("link", { name: "Datasets", exact: true }).click();
  await page.getByRole("button", { name: "Edit a copy" }).first().click();
  await expect(page.getByLabel("Dataset name")).toHaveValue(/revision/);
  await page.getByLabel("Dataset name").fill("Browser revision");
  await page
    .getByLabel("User instruction", { exact: true })
    .fill("What is a musical octave?");
  await page
    .getByLabel("Assistant response", { exact: true })
    .fill("An interval with a two-to-one frequency ratio.");
  await page.getByRole("button", { name: "Append example to dataset" }).click();
  await page.getByRole("button", { name: "Save dataset version" }).click();
  await expect(
    page.getByRole("cell", { name: "Browser revision" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Regression studies" }).click();
  await page.getByLabel("Optimizer steps").fill("1");
  await page.getByLabel("Generation limit").fill("4");
  await page.getByRole("button", { name: "Run matched study" }).click();
  await expect(
    page.getByRole("heading", { name: "Capability trajectory" }),
  ).toBeVisible();
  await expect(page.getByText(/paired scored tasks/)).toBeVisible();
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Capability trajectory" }),
  ).toBeVisible();
  await page
    .getByLabel("Alternate prompting protocol")
    .selectOption("few-shot");
  await page
    .getByRole("button", { name: "Re-evaluate saved checkpoints" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Sensitivity by task" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
test("miniature forward pass and mobile navigation", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#mini");
  await page.getByRole("button", { name: "Run miniature GPT" }).click();
  await expect(
    page.getByRole("heading", { name: "Forward-pass microscope" }),
  ).toBeVisible();
  await page
    .getByLabel("Forward-pass stage")
    .selectOption({ label: "Attention softmax" });
  await expect(page.locator("#trace .cell").first()).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Experiment history" })
    .click();
  await expect(
    page.getByRole("heading", { name: "All experiments" }),
  ).toBeVisible();
});
