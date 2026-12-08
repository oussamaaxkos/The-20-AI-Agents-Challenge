from tools.logs import (
    get_application_logs,
    filter_logs_by_level,
)

from tools.metrics import (
    get_infrastructure_metrics,
    get_database_status,
    get_service_status,
)

def test_incident_tools():
    print("\n===== APPLICATION LOGS =====")
    print(get_application_logs.invoke({}))

    print("\n===== ERROR LOGS =====")
    print(filter_logs_by_level.invoke({"level":"ERROR"}))

    print("\n===== INFRASTRUCTURE METRICS =====")
    print(get_infrastructure_metrics.invoke({}))

    print("\n ===== DATABASE STATUS =====")
    print(get_database_status.invoke({}))

    print("\n===== SERVICE STATUS =====")
    print(get_service_status.invoke({}))

if __name__ == "__main__":
    test_incident_tools()