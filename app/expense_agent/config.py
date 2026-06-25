import os


class ExpenseAgentConfig:
    @property
    def threshold(self) -> float:
        return float(os.environ.get("EXPENSE_THRESHOLD", "100.0"))

    @property
    def model(self) -> str:
        return os.environ.get("EXPENSE_MODEL", "gemini-3.1-flash-lite")


config = ExpenseAgentConfig()
