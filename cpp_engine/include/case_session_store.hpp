#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace rt {

// Decode one quoted JSON token. Reject NUL, malformed UTF-8 and unpaired surrogates.
bool decode_case_string(std::string_view quoted, std::string& value);

// Handles for the same ledger share state until the last handle closes. Empty
// paths use data/cases_catalog.jsonl. The initial catalog has no active case.
class CaseSessionStore {
public:
    explicit CaseSessionStore(const std::string& path = {});
    static std::shared_ptr<CaseSessionStore> open(const std::string& path = {});

    std::string create(const std::string& note);
    bool select(const std::string& id);
    std::string active_id() const;
    std::size_t count() const;
    std::string json() const;

    // Use the owner at capture, not the active case at completion. An empty
    // owner denotes media recorded outside a case and is never reassigned.
    void add_clip(const std::string& id, const std::string& path);
    void add_dicom(const std::string& id, const std::string& path);
    void update_quality(const std::string& id, double score);

private:
    struct State;
    std::shared_ptr<State> state_;
};

}  // namespace rt
