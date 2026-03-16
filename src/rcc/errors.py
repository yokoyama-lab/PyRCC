class RCCError(Exception):
    """Base error for the RCC prototype."""


class ParseError(RCCError):
    """Raised when input C cannot be parsed or lowered."""


class ValidationError(RCCError):
    """Raised when parsed C falls outside the supported subset."""


class UnsupportedSyntaxError(ValidationError):
    """Raised for syntax that is deliberately out of scope."""


class VerificationError(RCCError):
    """Raised when randomized verification finds a semantic mismatch."""

    def __init__(self, message: str, *, failure: object | None = None):
        super().__init__(message)
        self.failure = failure
