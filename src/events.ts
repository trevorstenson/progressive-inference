export type EventHandler<T> = T extends void ? () => void : (data: T) => void;

/**
 * A minimal, fully type-safe event emitter.
 * Generic parameter T is a map of event names to their payload types.
 */
export class TypedEventEmitter<T extends Record<string, unknown>> {
  private listeners = new Map<keyof T, Set<EventHandler<unknown>>>();

  /** Subscribe to an event */
  on<K extends keyof T>(event: K, handler: EventHandler<T[K]>): void {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event)!.add(handler as EventHandler<unknown>);
  }

  /** Unsubscribe from an event */
  off<K extends keyof T>(event: K, handler: EventHandler<T[K]>): void {
    this.listeners.get(event)?.delete(handler as EventHandler<unknown>);
  }

  /** Emit an event to all registered listeners */
  emit<K extends keyof T>(
    ...args: T[K] extends void ? [event: K] : [event: K, data: T[K]]
  ): void {
    const [event, data] = args;
    const handlers = this.listeners.get(event);
    if (handlers) {
      for (const handler of handlers) {
        (handler as (data?: unknown) => void)(data);
      }
    }
  }
}
