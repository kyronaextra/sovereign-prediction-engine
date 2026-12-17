fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 { return Err("usage: sovereign-ev P_Q32 PRICE_MICROS COST_MICROS".into()); }
    let value = sovereign_ev::expected_value(args[1].parse()?, args[2].parse()?, args[3].parse()?)?;
    println!("{}",value);
    Ok(())
}
