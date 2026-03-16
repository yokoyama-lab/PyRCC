from .errors import ParseError, RCCError, UnsupportedSyntaxError, ValidationError, VerificationError
from .frontend import parse_program
from .interpreter import (
    ExecutionResult,
    History,
    TraceEvent,
    TraceResult,
    execute_program,
    format_trace,
    trace_event_to_dict,
    trace_program,
    trace_to_dict,
)
from .codegen_c import emit_c_bundle, emit_c_header, emit_c_source, runtime_header_path
from .pretty_ir import format_program
from .report import build_report, format_report, report_to_dict
from .transform import build_forward_program, build_reverse_program
from .verify import (
    VerificationFailure,
    VerificationSummary,
    format_verification_failure,
    format_verification_summary,
    verification_failure_to_dict,
    verification_summary_to_dict,
    verify_program,
)

__all__ = [
    "ExecutionResult",
    "History",
    "ParseError",
    "RCCError",
    "TraceEvent",
    "TraceResult",
    "UnsupportedSyntaxError",
    "ValidationError",
    "VerificationFailure",
    "VerificationError",
    "VerificationSummary",
    "build_forward_program",
    "build_report",
    "build_reverse_program",
    "emit_c_bundle",
    "emit_c_header",
    "emit_c_source",
    "execute_program",
    "format_trace",
    "format_program",
    "format_verification_failure",
    "format_report",
    "format_verification_summary",
    "parse_program",
    "report_to_dict",
    "runtime_header_path",
    "trace_event_to_dict",
    "trace_program",
    "trace_to_dict",
    "verification_failure_to_dict",
    "verification_summary_to_dict",
    "verify_program",
]
