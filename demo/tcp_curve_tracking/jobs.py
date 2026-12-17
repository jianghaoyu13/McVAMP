"""Process-isolated native solves with revision-checked publication and cancellation."""

import multiprocessing as mp
import queue


def worker(request, output):
    try:
        from .model import Model
        from .recorded_engine import engine_from_request
        model = Model(recorded=bool(request.get("recording")), ignore_collisions=request["options"].get("ignore_collisions", False))
        results = []
        for method in request["methods"]:
            engine = engine_from_request(model, request,
                            on_progress=lambda message: output.put(("progress", message)))
            result = engine.solve(method)
            result.request["scene"] = request["scene"]
            results.append(result)
        output.put(("done", results))
    except Exception as error:
        import traceback
        output.put(("error", f"{type(error).__name__}: {error}\n{traceback.format_exc()}"))


class Jobs:
    def __init__(self):
        self.context = mp.get_context("spawn")
        self.process = self.queue = None
        self.revision = 0

    def cancel(self):
        self.revision += 1
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
            self.process.close()
            self.process = None
        if self.queue is not None:
            self.queue.close()
            self.queue = None

    def submit(self, request):
        self.cancel()
        self.queue = self.context.Queue()
        self.process = self.context.Process(target=worker, args=(request, self.queue), daemon=True)
        self.process.start()
        return self.revision

    def poll(self, revision):
        if revision != self.revision or self.queue is None:
            return []
        output = []
        while True:
            try:
                output.append(self.queue.get_nowait())
            except queue.Empty:
                break
        if self.process is not None and not self.process.is_alive() and not output:
            output.append(("error", f"Worker exited without a result (exit code {self.process.exitcode})"))
        return output
