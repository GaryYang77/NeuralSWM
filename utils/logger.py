import logging
import inspect

def create_logger():
    """Configure logger to display time and code line number"""
    caller_frame = inspect.stack()[1]
    caller_module = inspect.getmodule(caller_frame.frame)
    logger_name = caller_module.__name__ if caller_module is not None else __name__
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    # If the logger already has handlers, do not add them again
    if logger.handlers:
        return logger
    
    # Create formatter including time, filename, line number, and message
    formatter = logging.Formatter(
        '[%(asctime)s](%(filename)s:%(lineno)d): %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Add handler to logger
    logger.addHandler(console_handler)
    
    return logger