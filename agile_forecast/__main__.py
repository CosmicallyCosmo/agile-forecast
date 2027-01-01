"""The commands. `agile-forecast --help` lists them.

Each imports what it needs only when it runs, so that `alerts-serve`, which
always runs, does not hold the libraries of the forecast in memory.
"""

import argparse
import json
import logging
import sys
from contextlib import closing
from pathlib import Path


def moment(text):
    import pandas as pd

    return pd.Timestamp(text)


def main():
    parser = argparse.ArgumentParser(prog="agile-forecast", description="A week of predicted Agile prices for each region.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, about, *options):
        added = commands.add_parser(name, help=about, description=about)
        for option in options:
            added.add_argument(f"--{option}", type=Path, required=True)
        return added

    past = command("backfill", "Fill the archive with what the public sources said in the past.", "archive")
    past.add_argument("--since", type=moment, required=True)
    past.add_argument("--until", type=moment, help="today, if left out")
    more = command("backfill-continent", "Add what the forecast of Germany's residual load needs to an archive that has the rest.", "archive")
    more.add_argument("--since", type=moment, required=True)
    more.add_argument("--until", type=moment, help="today, if left out")
    three = command("backfill-residual", "Add what the forecasts of the residual load of Germany, France and Britain need to an archive that has the rest.", "archive")
    three.add_argument("--since", type=moment, required=True, help="more than a year ago, as they learn from a year")
    three.add_argument("--until", type=moment, help="today, if left out")
    updated = command("update", "Fetch the latest inputs, train, and write a file for each region. For the server.", "archive", "bundle", "out")
    updated.add_argument("--keep-model", action="store_true", help="use the bundle as it is")
    tested = command("score", "Test the model on the past: train and predict as if at 16:15 each day.", "archive")
    tested.add_argument("--since", type=moment, required=True)
    remade = command("remake-record", "Make the record of a time before there were forecasts: each made again, as if at 11:15, on what was public then.", "archive", "out")
    remade.add_argument("--since", type=moment, required=True, help="the first day of the record")
    remade.add_argument("--until", type=moment, required=True, help="the last")
    remade.add_argument("--jobs", type=int, default=1, help="how many to make at a time, about 45 seconds each")
    auctioned = command("record-after-auction", "Fill in what a record of the past lacks of the forecasts made after the hourly auction, from its prices.", "archive")
    auctioned.add_argument("--record", type=Path, required=True, help="the folder with a file for each month")
    learnt = command("fit-free-hours", "Learn the chance of EDF's free hours again, from more than a year of the past, and add it to free_hours.json in the code.", "archive")
    learnt.add_argument("--since", type=moment, required=True, help="the first day to learn from")
    learnt.add_argument("--until", type=moment, required=True, help="learn from nothing that was known from this day on")
    replayed = command("replay-free-hours", "Fill in the chance of EDF's free hours that would have been given before there were any, for the site's past days.", "archive")
    replayed.add_argument("--since", type=moment, required=True, help="the first morning")
    backtested = command("backtest-free-hours", "Write how the chance of EDF's free hours would have done on each past day, by weights learnt only from before it.", "archive", "out")
    backtested.add_argument("--since", type=moment, required=True, help="the first day to write")
    backtested.add_argument("--learn-since", type=moment, required=True, help="the first morning to learn from, more than a year before")
    backtested.add_argument("--until", type=moment, help="go by nothing that was known from this day on. Now, if left out")
    backtested.add_argument("--edf", type=Path, help="EDF's own prices by half hour, in pence, to say when it charged nothing")
    command("shadow-score", "Print how the methods that are kept but not shown have done so far, beside the live forecast.", "archive")
    earlier = command("shadow-past", "Give those methods forecasts of the past to learn from, out of files like those of remake-record.", "archive")
    earlier.add_argument("--record", type=Path, required=True, help="the folder with a file for each month")
    checked = command("health", "Note how old the prices, the forecast and the model are.", "archive", "bundle", "out")
    checked.add_argument("--api", help="where to read prices instead of from Octopus, to check a server that passes them on")
    checked.add_argument("--alerts", type=Path, help="the alerts' subscribers, to note when alerts-send last ran")

    files = command("files", "Write each region's prices, ready made, for the site. It asks Octopus only when there may be new ones.", "out")
    files.add_argument("--api", help="where to read prices instead of from Octopus")

    explained = command("why", "Write what moved each day's price, from the archive, with what powered Britain. For the site's page about that.", "archive", "out")
    explained.add_argument("--since", type=moment, help="the first day to write, for a server that has none yet. A week ago, if left out")

    command("scene", "Write the weather in each region and how hard its power station works, for the picture behind the pages.", "out")

    command("alerts-serve", "Take visitors' choices of price alerts, on 127.0.0.1 behind nginx. It runs until it is stopped.", "out", "alerts")
    command("alerts-send", "Tell subscribers of low prices in the files of prices and the forecast. It asks Octopus nothing.", "out", "alerts")

    kept = command("compare-log", "Keep AgilePredict's latest forecast beside ours. Private: see compare.py.", "log")
    kept.add_argument("--ours", type=Path, required=True, help="our file for region A")
    command("compare-report", "Print how the two have done so far.", "log")

    told = command("summary", "Send an email on how the server is and how much the site is used. Private: see summary.py.", "out", "alerts", "log", "state")
    told.add_argument("--dry-run", action="store_true", help="print the email, and send nothing")

    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if options.command == "alerts-serve":
        from .alerts_server import serve

        serve(options.out, options.alerts)
        return 0
    if options.command == "alerts-send":
        from .alerts import send_alerts

        send_alerts(options.out, options.alerts)
        return 0

    import pandas as pd

    from .archive import Archive, run_moments
    from .model import BundleError
    from .output import OutputError
    from .sources import OCTOPUS, SourceError, bank_holidays

    try:
        if options.command == "health":
            from .health import health

            print(json.dumps(health(options.out, options.bundle, options.archive, options.api or OCTOPUS, alerts=options.alerts), indent=2))
            return 0
        if options.command == "files":
            from .edf import write_edf
            from .files import write_files

            write_files(options.out, options.api or OCTOPUS)
            # Last, and with a client of its own that gives up within a minute if EDF hangs, so that nothing at EDF holds up Octopus's.
            if not options.api:
                write_edf(options.out)
            return 0
        if options.command == "scene":
            from .scene import write_scene

            write_scene(options.out)
            return 0
        if options.command.startswith("compare"):
            from . import compare

            if options.command == "compare-log":
                compare.log(options.log, options.ours)
            else:
                print(compare.report(options.log))
            return 0
        if options.command == "summary":
            from .summary import SummaryError, send_summary

            try:
                send_summary(options.out, options.alerts, options.log, options.state, options.dry_run)
            except SummaryError as error:
                logging.error("%s", error)
                return 1
            return 0
        if options.command == "remake-record":
            from .remake import remake

            remake(options.archive, options.out, options.since, options.until, options.jobs, bank_holidays())
            return 0
        with closing(Archive(options.archive)) as archive:
            if options.command == "backfill":
                from .backfill import backfill

                backfill(archive, options.since, options.until or pd.Timestamp.now().normalize())
            elif options.command == "backfill-continent":
                from .backfill import continent_alone

                continent_alone(archive, options.since, options.until or pd.Timestamp.now().normalize())
            elif options.command == "backfill-residual":
                from .backfill import residual_alone

                residual_alone(archive, options.since, options.until or pd.Timestamp.now().normalize())
            elif options.command == "why":
                from .why import write_why

                write_why(archive, options.out, since=options.since)
            elif options.command == "shadow-score":
                from .shadow import score

                print(score(archive))
            elif options.command == "shadow-past":
                from .shadow import add_past

                add_past(archive, options.record)
            elif options.command == "record-after-auction":
                from .remake import add_after_auction

                add_after_auction(options.record, archive.auction())
            elif options.command == "fit-free-hours":
                from .free_hours import learn

                print(json.dumps(learn(archive, options.since.tz_localize("UTC"), options.until.tz_localize("UTC"), bank_holidays()), indent=2))
            elif options.command == "replay-free-hours":
                from .free_hours import replay

                replay(archive, options.since.tz_localize("UTC"), pd.Timestamp.now(tz="UTC").floor("s"), bank_holidays())
            elif options.command == "backtest-free-hours":
                from .free_backtest import write

                until = options.until.tz_localize("UTC") if options.until else pd.Timestamp.now(tz="UTC").floor("s")
                write(archive, options.out, options.since, options.learn_since.tz_localize("UTC"), until, bank_holidays(), options.edf)
            elif options.command == "score":
                from .score import replay, report

                since = options.since.tz_localize("UTC")
                days = pd.date_range(since, pd.Timestamp.now(tz="UTC") - pd.Timedelta("1D"), freq="D")
                print(report(replay(archive, [run_moments(day)[2] for day in days], bank_holidays())))
            else:
                from .run import keep, update

                update(archive, options.bundle, options.out, retrain=not options.keep_model, once_out=lambda: keep(archive))
    except (BundleError, OutputError, SourceError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
