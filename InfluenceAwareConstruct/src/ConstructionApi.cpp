#include "ConstructionApi.h"

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "DataProc.h"
#include "GreedySearch.h"
#include "Machine.h"

namespace {

std::string JsonEscape(const std::string &value) {
    std::ostringstream output;
    for (const unsigned char character : value) {
        switch (character) {
            case '"':
                output << "\\\"";
                break;
            case '\\':
                output << "\\\\";
                break;
            case '\b':
                output << "\\b";
                break;
            case '\f':
                output << "\\f";
                break;
            case '\n':
                output << "\\n";
                break;
            case '\r':
                output << "\\r";
                break;
            case '\t':
                output << "\\t";
                break;
            default:
                if (character < 0x20) {
                    output << "\\u"
                           << std::hex
                           << std::setw(4)
                           << std::setfill('0')
                           << static_cast<int>(character)
                           << std::dec;
                } else {
                    output << character;
                }
        }
    }
    return output.str();
}

void AppendMetricJson(
    std::ostringstream &output,
    const InitialMethodMetrics &metrics,
    const bool trailing_comma) {
    output << "{"
           << "\"makespan\":" << metrics.makespan << ","
           << "\"delivery_cost\":" << metrics.cost << ","
           << "\"total_energy\":" << metrics.energy << ","
           << "\"combined_objective\":"
           << std::setprecision(12)
           << metrics.combined_objective
           << "}";
    if (trailing_comma) {
        output << ",";
    }
}

std::string FileName(const std::string &path) {
    return std::filesystem::path(path).filename().string();
}

int AggregateTransportTime(const ConstructionResult &result) {
    if (Machine::transport_time_matrix.empty()) {
        return 0;
    }
    std::unordered_map<long long, int> machine_by_process;
    for (const auto &machine_items :
         result.schedule.get_schedule_items()) {
        for (const auto &operation : machine_items.schedule_process) {
            const long long key =
                (static_cast<long long>(operation.job_id) << 32) ^
                static_cast<unsigned int>(operation.process_id);
            machine_by_process[key] = machine_items.machine_id;
        }
    }
    int total = 0;
    for (const auto &job : result.jobs) {
        int previous_machine = -1;
        for (int operation_id = 0;
             operation_id < job.get_process_count();
             ++operation_id) {
            const long long key =
                (static_cast<long long>(job.get_job_id()) << 32) ^
                static_cast<unsigned int>(operation_id);
            const auto machine_it = machine_by_process.find(key);
            if (machine_it == machine_by_process.end()) {
                continue;
            }
            const int machine_id = machine_it->second;
            if (previous_machine >= 0 &&
                previous_machine != machine_id) {
                total += Machine::transport_time_matrix
                    [previous_machine][machine_id];
            }
            previous_machine = machine_id;
        }
    }
    return total;
}

void ApplyFifoBaseline(Schedule &schedule, const Schedule &fifo) {
    schedule.set_fifo_total_time(fifo.get_fifo_total_time());
    schedule.set_fifo_earliness_tardiness_cost(
        fifo.get_fifo_earliness_tardiness_cost());
    schedule.set_fifo_energy_cost(fifo.get_fifo_energy_cost());
    CalculateCombinedObjective(schedule);
}

Schedule RefineSchedule(
    const Schedule &initial,
    const std::vector<Job> &jobs,
    const std::vector<std::string> &job_list,
    std::vector<Machine> &machines,
    const int max_iterations = 16) {
    std::unordered_map<int, const Job *> jobs_by_id;
    jobs_by_id.reserve(jobs.size());
    for (const auto &job : jobs) {
        jobs_by_id[job.get_job_id()] = &job;
    }

    Schedule current = initial;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        std::vector<Schedule_item> best_items;
        Schedule best_schedule = current;
        double best_objective = current.get_combined_objective();

        const auto consider =
            [&](const std::vector<Schedule_item> &candidate_items) {
                std::vector<Schedule_item> graph_items = candidate_items;
                Schedule graph_schedule = current;
                const auto graph = ScheduleItemsToGraph(
                    graph_schedule,
                    graph_items,
                    jobs,
                    job_list,
                    false,
                    machines);
                if (hasCycle(graph)) {
                    return;
                }
                std::vector<Schedule_item> scored_items = candidate_items;
                Schedule candidate = current;
                candidate.set_schedule_items(scored_items);
                ScheduleItemsToGraph(
                    candidate,
                    scored_items,
                    jobs,
                    job_list,
                    true,
                    machines);
                if (candidate.get_combined_objective() <
                    best_objective - 1e-12) {
                    best_objective = candidate.get_combined_objective();
                    best_items = candidate_items;
                    best_schedule = candidate;
                }
            };

        const auto &items = current.get_schedule_items();
        for (int source_machine = 0;
             source_machine < static_cast<int>(items.size());
             ++source_machine) {
            for (int source_index = 0;
                 source_index <
                     static_cast<int>(
                         items[source_machine].schedule_process.size());
                 ++source_index) {
                const auto operation =
                    items[source_machine].schedule_process[source_index];
                const auto job_it = jobs_by_id.find(operation.job_id);
                if (job_it == jobs_by_id.end()) {
                    continue;
                }
                const Job &job = *job_it->second;
                if (operation.process_id < 0 ||
                    operation.process_id >= job.get_process_count()) {
                    continue;
                }
                for (const auto &alternative :
                     job.get_job_process()[operation.process_id].process_item) {
                    const int target_machine = alternative.machine_id;
                    if (target_machine == source_machine ||
                        target_machine < 0 ||
                        target_machine >=
                            static_cast<int>(items.size())) {
                        continue;
                    }

                    std::vector<Schedule_item> candidate_items = items;
                    auto &source_processes =
                        candidate_items[source_machine].schedule_process;
                    source_processes.erase(
                        source_processes.begin() + source_index);
                    candidate_items[source_machine].process_count--;

                    auto &target_processes =
                        candidate_items[target_machine].schedule_process;
                    int target_index =
                        static_cast<int>(target_processes.size());
                    for (int index = 0;
                         index < static_cast<int>(target_processes.size());
                         ++index) {
                        const auto &resident = target_processes[index];
                        if (resident.job_id == operation.job_id &&
                            resident.process_id > operation.process_id) {
                            target_index = index;
                            break;
                        }
                    }
                    target_processes.insert(
                        target_processes.begin() + target_index,
                        operation);
                    candidate_items[target_machine].process_count++;
                    consider(candidate_items);
                }
            }

            for (int index = 1;
                 index < static_cast<int>(
                     items[source_machine].schedule_process.size());
                 ++index) {
                std::vector<Schedule_item> candidate_items = items;
                auto &processes =
                    candidate_items[source_machine].schedule_process;
                std::swap(processes[index - 1], processes[index]);
                consider(candidate_items);
            }
        }

        if (best_items.empty()) {
            break;
        }
        current = best_schedule;
    }
    return current;
}

Schedule BuildInfluenceAwareCandidate(
    std::vector<Job> &jobs,
    std::vector<Machine> initial_machines,
    std::vector<std::string> job_list,
    const Schedule &fifo) {
    const std::vector<InfluenceAwareProfile> profiles = {
        {0.45, 0.15, 0.20, 0.20, 0.0, 0.0, 0.0},
        {0.25, 0.35, 0.20, 0.20, 0.0, 0.0, 0.0},
        {0.30, 0.15, 0.40, 0.15, 0.0, 0.0, 0.0},
        {0.30, 0.15, 0.15, 0.40, 0.0, 0.0, 0.0},
        {0.40, 0.20, 0.15, 0.25, 0.0, 0.0, 0.0},
        {0.30, 0.20, 0.25, 0.25, 0.55, 0.30, 0.15},
        {0.30, 0.20, 0.25, 0.25, 0.35, 0.50, 0.15},
        {0.30, 0.20, 0.25, 0.25, 0.45, 0.20, 0.35},
        {0.45, 0.15, 0.20, 0.20, 0.35, 0.50, 0.15},
        {0.25, 0.35, 0.20, 0.20, 0.55, 0.30, 0.15},
        {0.30, 0.15, 0.40, 0.15, 0.45, 0.20, 0.35},
        {0.30, 0.15, 0.15, 0.40, 0.35, 0.50, 0.15},
    };
    const std::vector<std::string> seed_methods = {
        "FIFO_EET",
        "FIFO_SPT",
        "MOPNR_SPT",
        "MOPNR_EET",
        "MWKR_SPT",
        "MWKR_EET",
    };
    std::vector<Machine> default_machines = initial_machines;
    Schedule best = InfluenceAwareConstruct(
        jobs,
        default_machines,
        job_list);
    ApplyFifoBaseline(best, fifo);

    for (const auto &profile : profiles) {
        std::vector<Machine> candidate_machines = initial_machines;
        Schedule candidate = InfluenceAwareConstruct(
            jobs,
            candidate_machines,
            job_list,
            profile);
        ApplyFifoBaseline(candidate, fifo);
        if (candidate.get_combined_objective() <
            best.get_combined_objective()) {
            best = candidate;
        }
    }

    for (const auto &method : seed_methods) {
        std::vector<Machine> candidate_machines = initial_machines;
        Schedule candidate = RunInitialMethod(
            method,
            jobs,
            candidate_machines,
            job_list);
        ApplyFifoBaseline(candidate, fifo);
        if (candidate.get_combined_objective() <
            best.get_combined_objective()) {
            best = candidate;
        }
    }
    std::vector<Machine> greedy_machines = initial_machines;
    Schedule greedy = GreedySearch(best, jobs, job_list, 80, greedy_machines);
    ApplyFifoBaseline(greedy, fifo);
    if (greedy.get_combined_objective() <
        best.get_combined_objective()) {
        best = greedy;
    }
    std::vector<Machine> refinement_machines = initial_machines;
    Schedule refined = RefineSchedule(
        best,
        jobs,
        job_list,
        refinement_machines);
    ApplyFifoBaseline(refined, fifo);
    if (refined.get_combined_objective() <
        best.get_combined_objective()) {
        best = refined;
    }

    return best;
}

}  // namespace

ConstructionResult ConstructFromDataset(const ConstructionConfig &config) {
    if (config.raw_file.empty()) {
        throw std::invalid_argument("Construction raw_file is required.");
    }
    const std::string method = NormalizeInitialMethodName(config.method);
    if (method.empty()) {
        std::ostringstream message;
        message << "Unsupported method '" << config.method << "'. Available:";
        for (const auto &name : InitialMethodNames()) {
            message << " " << name;
        }
        throw std::invalid_argument(message.str());
    }

    std::vector<Machine> machines;
    std::vector<Job> jobs;
    std::vector<Order> orders;
    Init(
        machines,
        jobs,
        orders,
        config.raw_file,
        config.additional_file,
        config.delivery_cost_file);

    std::vector<std::string> job_list;
    OrderToJobList(orders, job_list);
    if (job_list.empty()) {
        throw std::runtime_error(
            "The dataset does not contain any schedulable jobs.");
    }

    std::vector<Machine> fifo_machines = machines;
    Schedule fifo = RunInitialMethod(
        "FIFO_SPT",
        jobs,
        fifo_machines,
        job_list);
    fifo.set_fifo_total_time(fifo.get_TotalTime());
    fifo.set_fifo_earliness_tardiness_cost(
        fifo.get_total_earliness_tardiness_cost());
    fifo.set_fifo_energy_cost(fifo.get_total_energy_cost());
    CalculateCombinedObjective(fifo);

    std::vector<Machine> method_machines = machines;
    Schedule schedule;
    if (method == "InfluenceAwareConstruct") {
        schedule = BuildInfluenceAwareCandidate(
            jobs,
            machines,
            job_list,
            fifo);
    } else {
        schedule = RunInitialMethod(
            method,
            jobs,
            method_machines,
            job_list);
    }
    schedule.set_fifo_total_time(fifo.get_fifo_total_time());
    schedule.set_fifo_earliness_tardiness_cost(
        fifo.get_fifo_earliness_tardiness_cost());
    schedule.set_fifo_energy_cost(fifo.get_fifo_energy_cost());
    CalculateCombinedObjective(schedule);

    ConstructionResult result;
    result.config = config;
    result.config.method = method;
    result.method = method;
    result.jobs = jobs;
    result.schedule = schedule;
    result.metrics = {
        method,
        schedule.get_TotalTime(),
        schedule.get_total_earliness_tardiness_cost(),
        schedule.get_total_energy_cost(),
        schedule.get_combined_objective(),
    };
    result.fifo_baseline = {
        "FIFO_SPT",
        fifo.get_TotalTime(),
        fifo.get_total_earliness_tardiness_cost(),
        fifo.get_total_energy_cost(),
        fifo.get_combined_objective(),
    };
    return result;
}

std::string ConstructionResultToJson(const ConstructionResult &result) {
    const Schedule &schedule = result.schedule;
    const auto &process_list = schedule.get_processList();
    const auto &start_times = schedule.get_start_time();
    std::unordered_map<std::string, int> process_index;
    process_index.reserve(process_list.size());
    for (int index = 0; index < static_cast<int>(process_list.size()); ++index) {
        process_index[process_list[index]] = index;
    }

    int operation_count = 0;
    int processing_time = 0;
    for (const auto &machine_items : schedule.get_schedule_items()) {
        operation_count += static_cast<int>(
            machine_items.schedule_process.size());
        for (const auto &operation : machine_items.schedule_process) {
            processing_time += GetProcessTime(
                result.jobs,
                machine_items.machine_id,
                operation.job_id,
                operation.process_id);
        }
    }
    const int transport_time = AggregateTransportTime(result);

    std::ostringstream output;
    output << std::setprecision(12);
    output << "{"
           << "\"success\":true,"
           << "\"instance\":\""
           << JsonEscape(FileName(result.config.raw_file))
           << "\","
           << "\"method\":\""
           << JsonEscape(result.method)
           << "\","
           << "\"dataset\":{"
           << "\"root\":\""
           << JsonEscape(result.config.dataset_root)
           << "\","
           << "\"raw_file\":\""
           << JsonEscape(result.config.raw_file)
           << "\","
           << "\"additional_file\":\""
           << JsonEscape(result.config.additional_file)
           << "\","
           << "\"delivery_cost_file\":\""
           << JsonEscape(result.config.delivery_cost_file)
           << "\""
           << "},"
           << "\"objectives\":";
    AppendMetricJson(output, result.metrics, true);
    output << "\"objective_breakdown\":{"
           << "\"makespan\":" << schedule.get_TotalTime() << ","
           << "\"processing_time\":" << processing_time << ","
           << "\"transport_time\":" << transport_time << ","
           << "\"delivery_cost\":"
           << schedule.get_total_earliness_tardiness_cost() << ","
           << "\"total_energy\":"
           << schedule.get_total_energy_cost() << ","
           << "\"processing_energy\":"
           << schedule.get_total_processing_energy() << ","
           << "\"transport_energy\":"
           << schedule.get_total_transportation_energy() << ","
           << "\"combined_objective\":"
           << schedule.get_combined_objective()
           << "},"
           << "\"fifo_baseline\":";
    AppendMetricJson(output, result.fifo_baseline, true);
    output << "\"schedule\":{"
           << "\"machine_count\":" << schedule.get_machine_count() << ","
           << "\"job_count\":" << result.jobs.size() << ","
           << "\"operation_count\":" << operation_count << ","
           << "\"operations\":[";

    bool first_operation = true;
    for (const auto &machine_items : schedule.get_schedule_items()) {
        int sequence = 0;
        for (const auto &operation : machine_items.schedule_process) {
            const std::string key =
                std::to_string(operation.job_id) + "-" +
                std::to_string(operation.process_id);
            const auto index_it = process_index.find(key);
            const int start_time =
                index_it == process_index.end() ||
                index_it->second >= static_cast<int>(start_times.size())
                    ? 0
                    : start_times[index_it->second];
            const int duration = GetProcessTime(
                result.jobs,
                machine_items.machine_id,
                operation.job_id,
                operation.process_id);
            if (!first_operation) {
                output << ",";
            }
            first_operation = false;
            output << "{"
                   << "\"machine_id\":" << machine_items.machine_id << ","
                   << "\"sequence\":" << sequence << ","
                   << "\"job_id\":" << operation.job_id << ","
                   << "\"operation_id\":" << operation.process_id << ","
                   << "\"start_time\":" << start_time << ","
                   << "\"end_time\":" << (start_time + duration)
                   << "}";
            ++sequence;
        }
    }
    output << "]}}";
    return output.str();
}
