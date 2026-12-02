class UndoRedo:
    def __init__(self, maximum: int = 50) -> None:
        self.maximum = maximum
        self.undo_stack = []
        self.redo_stack = []

    def push(self, snapshot) -> None:
        self.undo_stack.append(snapshot)
        self.undo_stack = self.undo_stack[-self.maximum:]
        self.redo_stack.clear()

    def undo(self, state) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(state.snapshot())
        state.restore(self.undo_stack.pop())
        return True

    def redo(self, state) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(state.snapshot())
        state.restore(self.redo_stack.pop())
        return True
