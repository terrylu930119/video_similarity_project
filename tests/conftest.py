"""Keep API globals and all service caches out of the real workspace during pytest."""
import os
import sys
import tempfile

_test_data = tempfile.TemporaryDirectory(prefix='vss_test_')
os.environ['VSS_DATA_DIR'] = _test_data.name


def pytest_sessionfinish(session, exitstatus):
    # Release native model handles and Windows file locks before temp cleanup.
    if 'core.text.v2_extractor' in sys.modules:
        sys.modules['core.text.v2_extractor'].text_model_manager.unload_all()
    if 'core.visual.v2_extractor' in sys.modules:
        sys.modules['core.visual.v2_extractor'].visual_backbone_manager.unload_all()
    if 'utils.logger' in sys.modules:
        log = sys.modules['utils.logger'].logger
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()
    _test_data.cleanup()
