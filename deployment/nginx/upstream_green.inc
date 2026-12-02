upstream cyclone_api_active {
    # Active GREEN slot inside blue-green Compose topology
    server api-green:8000 max_fails=2 fail_timeout=5s;
}
