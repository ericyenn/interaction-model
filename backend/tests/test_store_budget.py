from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
from app.store import Store, BudgetExceeded


def test_reservations_survive_restart_and_concurrent_dispatch(tmp_path):
    path=tmp_path/'state.sqlite'
    store=Store(path)
    store.reserve('first',Decimal('9.99'))
    def reserve(i):
        try:
            Store(path).reserve(str(i),Decimal('.01'))
            return True
        except BudgetExceeded:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve,range(4))) == 1
    assert Store(path).usage()['committed_usd'] == 10


def test_unknown_billing_retains_reservation_and_clear_preserves_spend(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    store.reserve('uncertain',Decimal('.02'))
    store.settle('uncertain',None)
    store.create_session('s',{'text':'secret paragraph'})
    store.append_event('s','input',{'text':'secret paragraph'})
    store.delete_session('s')
    assert store.events_after('s',0) == []
    assert store.usage()['committed_usd'] == .02


def test_settlement_is_idempotent_and_event_cursor_is_ordered(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    store.reserve('one',Decimal('.03'))
    store.settle('one',Decimal('.01'))
    store.settle('one',Decimal('.02'))
    assert store.usage()['committed_usd'] == .01
    store.create_session('s',{})
    a=store.append_event('s','input',{'text':'a'})
    b=store.append_event('s','input',{'text':'b'})
    assert [e['id'] for e in store.events_after('s',a)] == [b]
