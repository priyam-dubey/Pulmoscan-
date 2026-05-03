import sys
from pulmoscan.Logger import logger


def get_error_detail(error: Exception) -> str:
    _, _, exc_tb = sys.exc_info()
    filename = exc_tb.tb_frame.f_code.co_filename
    line_no = exc_tb.tb_lineno
    return f"Error in [{filename}] at line [{line_no}]: {str(error)}"


class PulmoScanException(Exception):
    def __init__(self, error_message: str, error_detail: Exception):
        super().__init__(error_message)
        self.error_message = get_error_detail(error_detail)
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message
