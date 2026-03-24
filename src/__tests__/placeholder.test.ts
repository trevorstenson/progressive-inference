import { describe, it, expect } from 'vitest';

describe('progressive-inference', () => {
  it('should have core types importable', async () => {
    const types = await import('../types.js');
    expect(types).toBeDefined();
  });
});
