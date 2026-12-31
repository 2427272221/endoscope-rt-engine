#include "rt_c_api.h"
#include "case_session_store.hpp"

#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

extern "C" RT_CORE_API const char* RT_CORE_CALL rt_cases_json(
    const char* case_store, const char* action, const char* value, int32_t* status) {
    const auto respond = [status](int32_t code, const char* json) {
        if (status) *status = code;
        return json;
    };
    constexpr auto invalid = R"({"error":"invalid case request"})";
    try {
        const std::string_view operation = action ? action : "";
        if (operation != "list" && operation != "create" && operation != "select") return respond(400, invalid);
        if (operation != "list" && !value) return respond(400, invalid);

        // Keep a mutation and its response together when HTTP requests race.
        static std::mutex requests;
        std::lock_guard lock(requests);
        rt::CaseSessionStore store(case_store ? case_store : "");
        if (operation == "create") store.create(value);
        if (operation == "select" && !store.select(value)) return respond(404, R"({"error":"unknown case"})");
        thread_local std::string response;
        response = store.json();
        return respond(200, response.c_str());
    } catch (const std::invalid_argument&) {
        return respond(400, invalid);
    } catch (...) {
        return respond(500, R"({"error":"case catalog unavailable"})");
    }
}
