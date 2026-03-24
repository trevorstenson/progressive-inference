declare module '@mlc-ai/web-llm' {
  export function CreateMLCEngine(
    model: string,
    options?: { initProgressCallback?: (report: { text: string; progress: number }) => void },
  ): Promise<unknown>;
}
