#include "mechanism.hpp"
#include "entity_shell.hpp"

#include <utilities/LoggerUtilities.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>

using namespace codeframe;

// Seen by the vision: neutral, no danger (red) and no food (green) signal
const sf::Color Mechanism::BOULDER_COLOR       = sf::Color( 140, 140, 140 );
const sf::Color Mechanism::GATE_COLOR          = sf::Color( 200, 200, 200 );
const sf::Color Mechanism::SWEEPER_COLOR       = sf::Color( 170, 170, 170 );
const sf::Color Mechanism::PLATE_COLOR         = sf::Color( 255, 255,   0 );
const sf::Color Mechanism::PLATE_PRESSED_COLOR = sf::Color( 255, 255, 160 );
const sf::Color Mechanism::DOOR_COLOR          = sf::Color( 220, 220, 220 );

namespace
{
    constexpr float DEGTORAD = 0.0174532925199432957F;
    constexpr float RADTODEG = 57.295779513082320876F;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Mechanism::Mechanism( const std::string& name ) :
    ConstElement( name ),
    KindName ( this, "Kind"     , std::string( "Gate" )      , cPropertyInfo().Kind( KIND_TEXT     ).Description("Boulder, Gate, Sweeper, Plate or Door") ),
    Position ( this, "Pos"      , Point2D<int>( 0, 0 )       , cPropertyInfo().Kind( KIND_2DPOINT  ).Description("Center at rest [px]: home of a boulder, closed place of a gate or door, pivot of a sweeper") ),
    Size     ( this, "Size"     , Point2D<int>( 100, 16 )    , cPropertyInfo().Kind( KIND_2DPOINT  ).Description("Width and height of the box [px], a sweeper turns around its center") ),
    Angle    ( this, "Angle"    , 0                          , cPropertyInfo().Kind( KIND_NUMBER   ).Description("Rotation at rest [deg]") ),
    Travel   ( this, "Travel"   , Point2D<int>( 0, 0 )       , cPropertyInfo().Kind( KIND_2DPOINT  ).Description("Gate and door: move from closed to open [px]") ),
    Period   ( this, "Period"   , 10.0F                      , cPropertyInfo().Kind( KIND_REAL     ).Description("Gate: one open and close cycle [s]. Boulder: seconds away from home until it is brought back, 0 = never") ),
    OpenShare( this, "OpenShare", 0.4F                       , cPropertyInfo().Kind( KIND_REAL     ).Description("Gate: share of the cycle it is open, 0..1") ),
    Phase    ( this, "Phase"    , 0.0F                       , cPropertyInfo().Kind( KIND_REAL     ).Description("Gate: start of the cycle, share of the period 0..1") ),
    MoveTime ( this, "MoveTime" , 1.0F                       , cPropertyInfo().Kind( KIND_REAL     ).Description("Gate and door: seconds to slide fully open or closed") ),
    Speed    ( this, "Speed"    , 90.0F                      , cPropertyInfo().Kind( KIND_REAL     ).Description("Sweeper: rotation speed [deg/s], negative turns the other way") ),
    Link     ( this, "Link"     , 0                          , cPropertyInfo().Kind( KIND_NUMBER   ).Description("Plate and door: a pressed plate opens every door with the same link") ),
    OpenTime ( this, "OpenTime" , 10.0F                      , cPropertyInfo().Kind( KIND_REAL     ).Description("Door: seconds it stays open after the plate was left") ),
    Required ( this, "Required" , 1                          , cPropertyInfo().Kind( KIND_NUMBER   ).Description("Plate: creatures needed on it at once") ),
    Density  ( this, "Density"  , 6.0F                       , cPropertyInfo().Kind( KIND_REAL     ).Description("Boulder: density, a creature has 1. Heavier is slower to push") ),
    m_appliedSignature( 0U ),
    m_drawPosition( 0.0F, 0.0F ),
    m_drawAngle( 0.0F ),
    m_kind( Kind::GATE ),
    m_pressed( false ),
    m_presses( 0U ),
    m_openings( 0U ),
    m_resets( 0U ),
    m_holdSeconds( 0.0F ),
    m_openness( 0.0F ),
    m_awaySeconds( 0.0F )
{
    // Placeholder body, rebuilt from the loaded properties on the first update
    b2PolygonShape* shape = new b2PolygonShape();
    shape->SetAsBox( 0.5F, 0.5F );

    GetDescriptor().Shape               = shape;
    GetDescriptor().BodyDef.type        = b2_staticBody;
    GetDescriptor().BodyDef.userData    = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.isSensor = true; // nothing collides with the placeholder
    GetDescriptor().Color               = GATE_COLOR;
}

/*****************************************************************************/
/**
  * @brief Kind from the text, case is ignored
 **
******************************************************************************/
Mechanism::Kind Mechanism::GetKind() const
{
    std::string name = KindName.GetConstValue();

    for (char& c : name)
    {
        c = (char)std::tolower( static_cast<unsigned char>( c ) );
    }

    if (name == "boulder") { return Kind::BOULDER; }
    if (name == "gate"   ) { return Kind::GATE;    }
    if (name == "sweeper") { return Kind::SWEEPER; }
    if (name == "plate"  ) { return Kind::PLATE;   }
    if (name == "door"   ) { return Kind::DOOR;    }

    return Kind::INVALID;
}

/*****************************************************************************/
/**
  * @brief Boulder 0.25, gate and sweeper 0.5, door 0.75, plate 1
 **
******************************************************************************/
float Mechanism::VisionTag() const
{
    switch (m_kind)
    {
        case Kind::BOULDER: return 0.25F;
        case Kind::GATE:    return 0.5F;
        case Kind::SWEEPER: return 0.5F;
        case Kind::DOOR:    return 0.75F;
        case Kind::PLATE:   return 1.0F;
        default:            return 0.0F;
    }
}

/*****************************************************************************/
/**
  * @brief Properties the body is built from
 **
******************************************************************************/
uint64_t Mechanism::Signature() const
{
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash]( const uint64_t value )
    {
        hash = (hash ^ value) * 1099511628211ULL;
    };

    mix( (uint64_t)GetKind() );
    mix( (uint64_t)(int64_t)Position.GetConstValue().X() );
    mix( (uint64_t)(int64_t)Position.GetConstValue().Y() );
    mix( (uint64_t)(int64_t)Size.GetConstValue().X() );
    mix( (uint64_t)(int64_t)Size.GetConstValue().Y() );
    mix( (uint64_t)(int64_t)Angle.GetConstValue() );
    mix( (uint64_t)std::lround( Density.GetConstValue() * 1000.0F ) );
    return hash | 1U; // never 0, 0 means not built
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
b2Vec2 Mechanism::HomeMeters() const
{
    const Point2D<int>& position = Position.GetConstValue();
    return b2Vec2( (float)position.X() / sDescriptor::PIXELS_IN_METER, (float)position.Y() / sDescriptor::PIXELS_IN_METER );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float Mechanism::AngleRadians() const
{
    return (float)Angle.GetConstValue() * DEGTORAD;
}

/*****************************************************************************/
/**
  * @brief Box of the size around the body center, type and colour of the kind,
  *        back to the rest position
 **
******************************************************************************/
void Mechanism::Rebuild( b2Body& body )
{
    m_kind = GetKind();

    while (body.GetFixtureList() != nullptr)
    {
        body.DestroyFixture( body.GetFixtureList() );
    }

    const Point2D<int>& size = Size.GetConstValue();
    const float halfWidth  = std::max( (float)size.X(), MIN_SIDE ) * 0.5F / sDescriptor::PIXELS_IN_METER;
    const float halfHeight = std::max( (float)size.Y(), MIN_SIDE ) * 0.5F / sDescriptor::PIXELS_IN_METER;

    b2PolygonShape* shape = new b2PolygonShape();
    shape->SetAsBox( halfWidth, halfHeight );

    delete GetDescriptor().Shape;
    GetDescriptor().Shape = shape;

    b2FixtureDef& fixture = GetDescriptor().FixtureDef;
    fixture.shape       = shape;
    fixture.density     = (m_kind == Kind::BOULDER) ? std::max( (float)Density, 0.1F ) : 1.0F;
    fixture.friction    = 0.3F;
    fixture.restitution = 0.0F;
    fixture.isSensor    = (m_kind == Kind::PLATE) || (m_kind == Kind::INVALID);

    switch (m_kind)
    {
        case Kind::BOULDER: body.SetType( b2_dynamicBody   ); SetColor( BOULDER_COLOR ); break;
        case Kind::GATE:    body.SetType( b2_kinematicBody ); SetColor( GATE_COLOR    ); break;
        case Kind::SWEEPER: body.SetType( b2_kinematicBody ); SetColor( SWEEPER_COLOR ); break;
        case Kind::DOOR:    body.SetType( b2_kinematicBody ); SetColor( DOOR_COLOR    ); break;
        default:            body.SetType( b2_staticBody    ); SetColor( PLATE_COLOR   ); break;
    }

    body.CreateFixture( &fixture );
    body.SetTransform( HomeMeters(), AngleRadians() );
    body.SetLinearVelocity( b2Vec2( 0.0F, 0.0F ) );
    body.SetAngularVelocity( 0.0F );
    body.SetLinearDamping ( (m_kind == Kind::BOULDER) ? BOULDER_DAMPING : 0.0F );
    body.SetAngularDamping( (m_kind == Kind::BOULDER) ? BOULDER_DAMPING : 0.0F );
    body.SetFixedRotation( m_kind == Kind::BOULDER ); // slides, a turned box would jam in its doorway
    body.SetAwake( true );

    m_openness    = 0.0F;
    m_holdSeconds = 0.0F;
    m_awaySeconds = 0.0F;
    m_pressed     = false;

    m_drawPosition     = sDescriptor::Meters2SFMLPixels( body.GetPosition() );
    m_drawAngle        = body.GetAngle();
    m_appliedSignature = Signature();
}

/*****************************************************************************/
/**
  * @brief Different creatures touching the body
 **
******************************************************************************/
uint32_t Mechanism::CreaturesTouching( const b2Body& body ) const
{
    std::set<const b2Body*> creatures;

    for (const b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        const PhysicsBody* otherBody = static_cast<const PhysicsBody*>( edge->other->GetUserData() );

        if (dynamic_cast<const EntityShell*>( otherBody ) != nullptr)
        {
            creatures.insert( edge->other );
        }
    }
    return (uint32_t)creatures.size();
}

/*****************************************************************************/
/**
  * @brief Openness towards the target at the move speed, the kinematic body
  *        gets the velocity that brings it there in the next step
 **
******************************************************************************/
void Mechanism::SlideTo( b2Body& body, const float target, const float stepTime )
{
    const float rate = stepTime / std::max( (float)MoveTime, stepTime );

    if (m_openness < target)
    {
        m_openness = std::min( m_openness + rate, target );
    }
    else
    {
        m_openness = std::max( m_openness - rate, target );
    }

    const Point2D<int>& travel  = Travel.GetConstValue();
    const b2Vec2        desired = HomeMeters() + m_openness * b2Vec2( (float)travel.X() / sDescriptor::PIXELS_IN_METER,
                                                                      (float)travel.Y() / sDescriptor::PIXELS_IN_METER );

    body.SetLinearVelocity( (1.0F / stepTime) * (desired - body.GetPosition()) );
    body.SetAngularVelocity( 0.0F );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float Mechanism::GetDisplacement() const
{
    const Point2D<int>& home = Position.GetConstValue();
    const float dx = m_drawPosition.x - (float)home.X();
    const float dy = m_drawPosition.y - (float)home.Y();
    return std::sqrt( dx * dx + dy * dy );
}

/*****************************************************************************/
/**
  * @brief Rebuilds after edits, then moves the part for the next step
 **
******************************************************************************/
void Mechanism::Update( const float time, const float stepTime )
{
    b2Body* body = GetDescriptor().Body;

    if (((b2Body*)nullptr == body) || (stepTime <= 0.0F))
    {
        return;
    }

    if (Signature() != m_appliedSignature)
    {
        Rebuild( *body );
    }

    switch (m_kind)
    {
        case Kind::PLATE:
        {
            const bool pressed = CreaturesTouching( *body ) >= (uint32_t)std::max( (int)Required, 1 );

            if (pressed && (m_pressed == false))
            {
                m_presses++;
            }
            m_pressed = pressed;
            break;
        }
        case Kind::GATE:
        {
            const float period = std::max( (float)Period, 0.1F );
            const float cycle  = time / period + (float)Phase;
            const float local  = cycle - std::floor( cycle );

            SlideTo( *body, (local < std::clamp( (float)OpenShare, 0.0F, 1.0F )) ? 1.0F : 0.0F, stepTime );
            break;
        }
        case Kind::DOOR:
        {
            SlideTo( *body, (m_holdSeconds > 0.0F) ? 1.0F : 0.0F, stepTime );
            m_holdSeconds = std::max( m_holdSeconds - stepTime, 0.0F );
            break;
        }
        case Kind::SWEEPER:
        {
            // Pivot stays, only the rotation
            body->SetLinearVelocity( (1.0F / stepTime) * (HomeMeters() - body->GetPosition()) );
            body->SetAngularVelocity( (float)Speed * DEGTORAD );
            break;
        }
        case Kind::BOULDER:
        {
            m_awaySeconds = (GetDisplacement() > BOULDER_MOVED) ? (m_awaySeconds + stepTime) : 0.0F;

            if (((float)Period > 0.0F) && (m_awaySeconds >= (float)Period) && (CreaturesTouching( *body ) == 0U))
            {
                body->SetTransform( HomeMeters(), AngleRadians() );
                body->SetLinearVelocity( b2Vec2( 0.0F, 0.0F ) );
                body->SetAngularVelocity( 0.0F );
                m_awaySeconds = 0.0F;
                m_resets++;
            }
            break;
        }
        default:
        {
            break;
        }
    }
}

/*****************************************************************************/
/**
  * @brief A plate of the link is pressed: open, hold for OpenTime after it is left
 **
******************************************************************************/
void Mechanism::Trigger()
{
    if (m_holdSeconds <= 0.0F)
    {
        m_openings++;
        LOGGER( LOG_INFO << "Door " << Identity().ObjectName() << " of link " << (int)Link << " opens" );
    }
    m_holdSeconds = std::max( (float)OpenTime, 0.0F );
}

/*****************************************************************************/
/**
  * @brief Remembers where the body is for drawing
 **
******************************************************************************/
void Mechanism::synchronize( b2Body& body )
{
    if (m_appliedSignature != 0U)
    {
        m_drawPosition = sDescriptor::Meters2SFMLPixels( body.GetPosition() );
        m_drawAngle    = body.GetAngle();
    }
}

/*****************************************************************************/
/**
  * @brief Box at the body place, before the first step at the rest place
 **
******************************************************************************/
void Mechanism::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    const Point2D<int>& size = Size.GetConstValue();
    const Kind          kind = GetKind();

    sf::Vector2f position = m_drawPosition;
    float        angle    = m_drawAngle;

    if (m_appliedSignature == 0U)
    {
        position = sf::Vector2f( (float)Position.GetConstValue().X(), (float)Position.GetConstValue().Y() );
        angle    = AngleRadians();
    }

    sf::RectangleShape box( sf::Vector2f( std::max( (float)size.X(), MIN_SIDE ), std::max( (float)size.Y(), MIN_SIDE ) ) );
    box.setOrigin( box.getSize() * 0.5F );
    box.setPosition( position );
    box.setRotation( sf::degrees( angle * RADTODEG ) );
    box.setOutlineThickness( 1.5F );

    switch (kind)
    {
        case Kind::BOULDER:
            box.setFillColor( sf::Color( 120, 95, 70 ) );
            box.setOutlineColor( sf::Color( 200, 170, 130 ) );
            break;
        case Kind::GATE:
            box.setFillColor( sf::Color( 90, 140, 220, 200 ) );
            box.setOutlineColor( sf::Color( 170, 210, 255 ) );
            break;
        case Kind::SWEEPER:
            box.setFillColor( sf::Color( 230, 140, 40, 220 ) );
            box.setOutlineColor( sf::Color( 255, 200, 120 ) );
            break;
        case Kind::DOOR:
            box.setFillColor( sf::Color( 160, 90, 200, 220 ) );
            box.setOutlineColor( sf::Color( 220, 170, 255 ) );
            break;
        case Kind::PLATE:
            box.setFillColor( m_pressed ? sf::Color( PLATE_PRESSED_COLOR.r, PLATE_PRESSED_COLOR.g, PLATE_PRESSED_COLOR.b, 160 )
                                        : sf::Color( PLATE_COLOR.r, PLATE_COLOR.g, PLATE_COLOR.b, 70 ) );
            box.setOutlineColor( PLATE_COLOR );
            break;
        default:
            box.setFillColor( sf::Color::Transparent );
            box.setOutlineColor( sf::Color( 255, 0, 255 ) );
            break;
    }

    target.draw( box, states );
}
