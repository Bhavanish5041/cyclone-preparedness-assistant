upstream cyclone_api_active {
    # Active BLUE slot inside blue-green Compose topology
    server api-blue:8000 max_fails=2 fail_timeout=5s;
}
