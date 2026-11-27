"""Shared staging and success-only commit rules for simulation episodes."""

from contextlib import contextmanager

from xyc.recording.alignment import RECORDING_CONTRACT
from xyc.recording.writer import LeRobotV3Writer


class EpisodeUnsuccessful(RuntimeError):
    """A scripted attempt ended without completing its task."""


@contextmanager
def open_episode(data_dir, config, robot):
    writer = LeRobotV3Writer(data_dir, config, width=robot.width, height=robot.height,
                             robot_assets={**robot.coordinates.assets, 'recording_contract': RECORDING_CONTRACT})
    try:
        writer.begin()
        yield writer
    finally:
        try:
            if writer.stage is not None and not writer.committing:
                writer.discard()
        finally:
            writer.close()


def finish_episode(writer, expert, *, interruption=None, confirmed=True):
    outcome = expert.result if expert is not None else None
    if expert is not None and (not confirmed or not outcome or not outcome.get('success')):
        reason = interruption or 'episode ended before confirmed success'
        raise EpisodeUnsuccessful(f'Scripted episode discarded: {reason}')
    recording = writer.save(interruption=interruption, outcome=outcome) if writer is not None else None
    return outcome, recording
