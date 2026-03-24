declare module '@huggingface/transformers' {
  type Pipeline = {
    (input: string, options?: Record<string, unknown>): Promise<unknown>;
    dispose?: () => void;
  };

  export function pipeline(
    task: string,
    model: string,
    options?: {
      progress_callback?: (progress: { progress?: number; status?: string }) => void;
    },
  ): Promise<Pipeline>;
}
