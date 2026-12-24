import { expect, type Page, type Request } from '@playwright/test';

/** Every request the page, its worker and its worklet make, in order. */
export function recordRequests(page: Page): Request[] {
  const seen: Request[] = [];
  page.context().on('request', (request) => seen.push(request));
  return seen;
}

/** Requests that got an answer. A request the browser blocked is attempted but never answered. */
export function recordResponses(page: Page): string[] {
  const seen: string[] = [];
  page
    .context()
    .on('response', (response) => seen.push(`${response.request().method()} ${response.url()}`));
  return seen;
}

export async function ready(page: Page): Promise<void> {
  await page.goto('./');
  await expect(page.locator('#status')).toHaveAttribute('data-ready', 'true', { timeout: 60_000 });
  await expect(page.locator('#clips button')).toHaveCount(10);
}

export async function result(page: Page): Promise<{
  label: string;
  best: string;
  confidence: number;
  probabilities: Record<string, number>;
  source: string;
}> {
  const box = page.locator('#result');
  return {
    label: (await box.getAttribute('data-label')) ?? '',
    best: (await box.getAttribute('data-best')) ?? '',
    confidence: Number(await box.getAttribute('data-confidence')),
    probabilities: JSON.parse((await box.getAttribute('data-probabilities')) ?? '{}') as Record<
      string,
      number
    >,
    source: (await box.getAttribute('data-source')) ?? '',
  };
}
