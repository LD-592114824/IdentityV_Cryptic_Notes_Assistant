import numpy as np
import pytest

from src.phosphorosis_runtime import JointController
from test_phosphorosis_joint import backend, observation


@pytest.mark.parametrize('action',['cancel','new_round','close'])
def test_queued_completion_cannot_revive_cancelled_or_closed_ui(action):
    b=backend();j=JointController(b);j.select_difficulty('difficulty')
    events=[];j._show_result=lambda *args:events.append('display')
    j._queue.put((j.session.generation,observation(),(np.zeros((20,20,3),np.uint8),None),None,None))
    j._completion_notified()
    ready=b.scheduled.pop()
    getattr(j,action)()
    ready()
    assert not events and j.session.best is None
    j.close()


def test_completion_event_and_safety_timer_cannot_publish_result_twice():
    b=backend();j=JointController(b);events=[]
    j._show_result=lambda *args:events.append('display')
    j._queue.put((j.session.generation,observation(),(None,None),None,None))
    j._completion_notified();j._completion_notified()
    assert len(b.scheduled)==1
    b.scheduled.pop()()
    j.drain()
    assert events==['display']
    j.close()
