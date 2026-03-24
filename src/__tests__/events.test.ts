import { describe, it, expect, vi } from 'vitest';
import { TypedEventEmitter } from '../events.js';

interface TestEvents {
  'data': { value: number };
  'message': string;
  'done': void;
}

describe('TypedEventEmitter', () => {
  it('calls handler when event is emitted', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler = vi.fn();
    emitter.on('data', handler);
    emitter.emit('data', { value: 42 });
    expect(handler).toHaveBeenCalledWith({ value: 42 });
  });

  it('supports multiple listeners for the same event', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler1 = vi.fn();
    const handler2 = vi.fn();
    emitter.on('data', handler1);
    emitter.on('data', handler2);
    emitter.emit('data', { value: 1 });
    expect(handler1).toHaveBeenCalledWith({ value: 1 });
    expect(handler2).toHaveBeenCalledWith({ value: 1 });
  });

  it('does not call handler after unsubscribe', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler = vi.fn();
    emitter.on('data', handler);
    emitter.off('data', handler);
    emitter.emit('data', { value: 99 });
    expect(handler).not.toHaveBeenCalled();
  });

  it('only removes the specific handler on off()', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler1 = vi.fn();
    const handler2 = vi.fn();
    emitter.on('message', handler1);
    emitter.on('message', handler2);
    emitter.off('message', handler1);
    emitter.emit('message', 'hello');
    expect(handler1).not.toHaveBeenCalled();
    expect(handler2).toHaveBeenCalledWith('hello');
  });

  it('handles void events without data argument', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler = vi.fn();
    emitter.on('done', handler);
    emitter.emit('done');
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('does nothing when emitting an event with no listeners', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    // Should not throw
    emitter.emit('data', { value: 1 });
  });

  it('does nothing when removing a handler that was never added', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler = vi.fn();
    // Should not throw
    emitter.off('data', handler);
  });

  it('calls handlers in order of registration', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const order: number[] = [];
    emitter.on('data', () => order.push(1));
    emitter.on('data', () => order.push(2));
    emitter.on('data', () => order.push(3));
    emitter.emit('data', { value: 0 });
    expect(order).toEqual([1, 2, 3]);
  });

  it('supports different event types independently', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const dataHandler = vi.fn();
    const messageHandler = vi.fn();
    emitter.on('data', dataHandler);
    emitter.on('message', messageHandler);

    emitter.emit('data', { value: 5 });
    expect(dataHandler).toHaveBeenCalledTimes(1);
    expect(messageHandler).not.toHaveBeenCalled();

    emitter.emit('message', 'test');
    expect(dataHandler).toHaveBeenCalledTimes(1);
    expect(messageHandler).toHaveBeenCalledTimes(1);
  });

  it('allows the same handler to be added and called only once per emit', () => {
    const emitter = new TypedEventEmitter<TestEvents>();
    const handler = vi.fn();
    // Adding same handler twice — Set-based, so it's only stored once
    emitter.on('data', handler);
    emitter.on('data', handler);
    emitter.emit('data', { value: 1 });
    expect(handler).toHaveBeenCalledTimes(1);
  });
});
