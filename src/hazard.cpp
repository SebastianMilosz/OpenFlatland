#include "hazard.hpp"
#include "entity_shell.hpp"

#include <cmath>

using namespace codeframe;

const sf::Color Hazard::SENSE_COLOR   = sf::Color( 255,  0,  0 );
const sf::Color Hazard::FILL_COLOR    = sf::Color( 255,  0,  0,  55 );
const sf::Color Hazard::OUTLINE_COLOR = sf::Color( 255, 70, 70, 200 );
const sf::Color Hazard::DRIFT_COLOR   = sf::Color( 220, 30, 30, 200 );

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Hazard::Hazard( const std::string& name, const codeframe::Point2D<int>& position, const float radius, const uint32_t zone, const bool drifting ) :
    ConstElement( name ),
    m_radius( radius ),
    m_damage( 0.0F ),
    m_zone( zone ),
    m_lifeSteps( 0 ),
    m_drifting( drifting ),
    m_heading( std::fmod( 0.37F * (float)position.X() + 0.11F * (float)position.Y(), 6.28318530718F ) ), // spread, not all the same way
    m_slowSteps( 0 ),
    m_home( position ),
    m_position( position ),
    m_appliedPosition( position )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set(0, 0);
    shape->m_radius = radius/sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.userData    = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().Color               = SENSE_COLOR;

    if (drifting == true)
    {
        // Solid: bounces off walls, pushes creatures, fruit and boulders, can be pushed
        GetDescriptor().BodyDef.type           = b2_dynamicBody;
        GetDescriptor().BodyDef.linearDamping  = 1.5F;
        GetDescriptor().BodyDef.fixedRotation  = true;
        GetDescriptor().FixtureDef.density     = 2.0F;
        GetDescriptor().FixtureDef.friction    = 0.2F;
        GetDescriptor().FixtureDef.restitution = 0.5F;
        GetDescriptor().FixtureDef.isSensor    = false;
    }
    else
    {
        GetDescriptor().BodyDef.type        = b2_staticBody;
        GetDescriptor().FixtureDef.isSensor = true; // creatures pass through, vision rays still see it
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Hazard::MoveTo( const codeframe::Point2D<int>& position )
{
    if (m_drifting == false)
    {
        m_position = position;
    }
}

/*****************************************************************************/
/**
  * @brief Wanders: the heading turns a little every step, against a wall it
  *        turns away, out of its zone it heads home
 **
******************************************************************************/
void Hazard::Steer( const float speed, const bool inZone, std::mt19937& generator )
{
    static constexpr float PI = 3.14159265F;

    b2Body* body = GetDescriptor().Body;

    if ((m_drifting == false) || ((b2Body*)nullptr == body))
    {
        return;
    }

    std::normal_distribution<float> noise( 0.0F, TURN_NOISE );
    m_heading += noise( generator );

    if (inZone == false)
    {
        const b2Vec2 home = sDescriptor::Pixels2Meters( b2Vec2( (float)m_home.X(), (float)m_home.Y() ) ) - body->GetPosition();
        m_heading = std::atan2( home.y, home.x );
    }

    // Held by a wall or a crowd: turn away
    m_slowSteps = (body->GetLinearVelocity().Length() < 0.3F * speed) ? (m_slowSteps + 1) : 0;

    if (m_slowSteps > STUCK_STEPS)
    {
        std::uniform_real_distribution<float> turn( 0.5F * PI, 1.5F * PI );
        m_heading  += turn( generator );
        m_slowSteps = 0;
    }

    const b2Vec2 wanted( speed * std::cos( m_heading ), speed * std::sin( m_heading ) );

    body->ApplyForceToCenter( (STEER_GAIN * body->GetMass()) * (wanted - body->GetLinearVelocity()), true );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Hazard::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    sf::CircleShape shape( m_radius );

    shape.setOrigin({ m_radius, m_radius });
    shape.setPosition({ (float)m_position.X(), (float)m_position.Y() });
    shape.setFillColor( m_drifting ? DRIFT_COLOR : FILL_COLOR );
    shape.setOutlineColor( OUTLINE_COLOR );
    shape.setOutlineThickness( 1.5F );
    target.draw( shape, states );
}

/*****************************************************************************/
/**
  * @brief Follows a move (still) or the body (drifting), drains every
  *        creature it touches
 **
******************************************************************************/
void Hazard::synchronize( b2Body& body )
{
    if (m_drifting == true)
    {
        const b2Vec2 position = sDescriptor::Meters2Pixels( body.GetPosition() );

        m_position        = Point2D<int>( (int)std::lround( position.x ), (int)std::lround( position.y ) );
        m_appliedPosition = m_position;
    }
    else if ((m_position.X() != m_appliedPosition.X()) || (m_position.Y() != m_appliedPosition.Y()))
    {
        body.SetTransform( b2Vec2( (float)m_position.X()/sDescriptor::PIXELS_IN_METER,
                                   (float)m_position.Y()/sDescriptor::PIXELS_IN_METER ), 0.0F );
        m_appliedPosition = m_position;
    }

    for (b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        PhysicsBody* otherBody = static_cast<PhysicsBody*>( edge->other->GetUserData() );
        EntityShell* shell     = dynamic_cast<EntityShell*>( otherBody );

        if ((EntityShell*)nullptr != shell)
        {
            shell->Energy().Drain( m_damage );
        }
    }
}
