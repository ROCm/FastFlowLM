/// \file kv_spill.hpp
/// \brief serve --kv-spill-dir: the folder where an unloaded model's prefix cache snapshots wait for its reload
/// \note Each server writes into <dir>/flm-<pid>, one <hash of the model's identity>.kvspill file per unloaded model
///       (PrefixSlotCache::spill / restore). The folder is emptied when the server starts and stops, also when it is
///       stopped by Ctrl+C, SIGTERM or SIGHUP (open() installs a handler that empties it, then lets the signal do what
///       it did before); folders of servers that are gone (killed, crashed) are removed at start. Only *.kvspill and
///       *.kvspill.tmp files are ever deleted.
#pragma once
#include <cstddef>
#include <string>

namespace flm::kv_spill {

/// \brief whether a process with this id runs (a server that still owns its flm-<pid> folder)
bool process_alive(unsigned long pid);

class SpillDir {
public:
    /// \brief turn spilling on: make <root>/flm-<this pid>, empty it, and remove the folders of exited servers
    /// \return false with `error` set when the folder cannot be made (spilling stays off)
    bool open(const std::string& root, size_t max_bytes, std::string& error);
    bool enabled() const { return !dir_.empty(); }
    /// \brief disk budget of all spill files together (--kv-spill-max-gb)
    size_t max_bytes() const { return max_bytes_; }
    /// \brief folders of exited servers open() removed
    int orphans_removed() const { return orphans_; }
    /// \brief the file of a model: the same identity gives the same file
    std::string file_for(const std::string& identity) const;
    /// \brief delete the least recently written spill files until all of them fit max_bytes, never `keep`
    /// \return how many were deleted
    int prune(const std::string& keep);
    /// \brief delete the spill files and the folder (clean shutdown); spilling is off afterwards
    void close();

private:
    std::string dir_;
    size_t max_bytes_ = 0;
    int orphans_ = 0;
};

} // namespace flm::kv_spill
